#include "asgard_term_manager.hpp"

#include "asgard_coefficients_mats.hpp" // also brings in small-mats module

#include "asgard_blas.hpp"

namespace asgard
{

// wav[d] will be the square-root of the product of xright[j] - xleft[j] for j \neq d
// this goes up to maximum num_dims
template<typename P>
void compute_wav_weights(int num_dims, std::array<P, max_num_dimensions> const &xleft,
                         std::array<P, max_num_dimensions> const &xright,
                         std::array<P, max_num_dimensions> &wav)
{
  // this algorithm reduces the number of flops to O(n) and does not use division
  P w = 1;
  wav[0] = 1;
  for (int d = 1; d < num_dims; d++) {
    w *= xright[d - 1] - xleft[d - 1];
    wav[d] = w;
  }
  w = 1;
  for (int d = num_dims - 2; d >= 0; d--) {
    w *= xright[d + 1] - xleft[d + 1];
    wav[d] *= w;
  }
  ASGARD_OMP_SIMD
  for (int d = 0; d < num_dims; d++)
    wav[d] = std::sqrt(wav[d]);
}

template<typename P>
term_entry<P>::term_entry(term_md<P> tin)
  : tmd(std::move(tin)), flux_dim(tmd.flux_dim())
{
  assert(not tmd.is_chain());
  if (tmd.is_interpolatory()) {
    return;
  }

  int const num_dims = tmd.num_dims();
  std::array<int, max_num_dimensions> active_dirs;

  int flux_dir = -1;
  int num_active = 0;
  for (int d : iindexof(num_dims))
  {
    auto const &t1d = tmd.dim(d);
    if (not t1d.is_identity()) {
      active_dirs[num_active++] = d;
      if (t1d.has_flux()) {
        flux_dir = d;
        if (num_active > 1)
          std::swap(active_dirs[0], active_dirs[num_active - 1]);
      }
    }
  }

  perm = kronmult::permutes(num_active, active_dirs, flux_dir);
}

template<typename P>
term_manager<P>::term_manager(prog_opts const &options, pde_domain<P> const &domain,
                              pde_scheme<P> &pde, sparse_grid &&grid_in)
  : max_level(options.max_level()), grid(std::move(grid_in)),
    conn(options.max_level()), hier(options.degree.value(), domain), basis(hier.degree()),
    moms(domain, max_level, basis, hier, std::move(pde.mlist), pde.mom_groups)
#ifdef ASGARD_USE_MPI
    , resources(options.mpicomm)
#endif
{
  int const num_dims = domain.num_dims();

  if (num_dims == 0)
    return;

  #ifdef ASGARD_USE_GPU
  grid.gpu_sync();
  #endif

  // domain left/right bounds (needed for mass and wav-coefficients for interp-bc)
  for (int d : iindexof(num_dims)) {
    xleft[d]  = pde.domain().xleft(d);
    xright[d] = pde.domain().xright(d);
  }

  if (pde.mass() and not pde.mass().is_identity())
    mass_term = std::move(pde.mass_);

  int const num_terms = pde.count_all_terms(); // counts also the terms inside chains
  std::vector<term_md<P>> &pde_terms = pde.terms_;

  { // copy over the group ids, keep flattened format
    pde.finalize_term_groups(); // if using groups, otherwise this does nothing

    term_groups.reserve(pde.term_groups.size());
    int ibegin = 0;
    for (auto const &tg : pde.term_groups) {
      int n = 0;
      for (int i : indexrange(tg))
        n += (pde_terms[i].is_chain()) ? pde_terms[i].num_chain() : 1;
      term_groups.emplace_back(ibegin, ibegin + n);
      ibegin += n;
    }
    source_groups.resize(pde.source_groups.size());
    for (int i : iindexof(pde.source_groups))
      source_groups[i].source_range = pde.source_groups[i];
  }

  terms.resize(num_terms);

  { // copy the terms from the pde_scheme
    // label chain-links and mark if interp or extra workspace is needed
    // at the end of this process, the pde object has no more terms (moved out)

    // workspaces are needed to process the chains, depends on the number of chains
    // resizing to non-empty so the workspace resize method will keep them updated
    int const max_num_chain = pde.max_term_chain();
    if (max_num_chain >= 2) t1.resize(1);
    if (max_num_chain >= 3) t2.resize(1);

    auto ir = terms.begin();
    for (int i : iindexof(pde_terms.size()))
    {
      if (pde_terms[i].is_chain()) {
        int const num_chain = pde_terms[i].num_chain();

        *ir = term_entry<P>(std::move(pde_terms[i].chain_[0]));
        ir++->num_chain = num_chain;
        for (int c = 1; c < num_chain; c++)
        {
          *ir = term_entry<P>(std::move(pde_terms[i].chain_[c]));
          ir++->mark_as_chain_link();
        }
      } else {
        *ir++ = term_entry<P>(std::move(pde_terms[i]));
      }
    }
    if (pde.has_interp_funcs)
      interp = interpolation_manager<P>(options, domain, hier, conn);

    if (pde.has_interp_bc) {
      // using a negative index will force re-init on first use
      ibc_grid.fill(sparse_grid(sparse_grid::generation_index{-1}));
      ibc_perm_up  = kronmult::permutes(num_dims - 1, conn_fill::upper);
      ibc_perm_low = kronmult::permutes(num_dims - 1, conn_fill::lower_udiag);

      compute_wav_weights(num_dims, xleft, xright, ibc_iwavscale);
    }
  }

  { // link terms to boundary-condition terms
    int num_bc = 0;
    for (auto &tt : terms) {
      int const n = static_cast<int>(tt.tmd.bc_flux_.size());
      tt.bc = indexrange(num_bc, num_bc + n);
      num_bc += n;
    }
    bcs.reserve(num_bc);
  }

  // index the groups for the sources
  if (not term_groups.empty()) {
    int num_bc = 0; // index for the boundary conditions
    for (int groupid : iindexof(term_groups)) {
      int n = 0; // count bc in this term group
      for (int it : indexrange(term_groups[groupid]))
        n += terms[it].bc.size();
      source_groups[groupid].bc_range = irange(num_bc, num_bc + n);
      num_bc += n;
    }
  }

  { // copy the boundary fluxes, set the proper chain levels and mark as sep/const
    std::array<int, max_num_dimensions> max_chain;
    max_chain.fill(-1);

    for (int tid : iindexof(terms)) {
      term_entry<P> &tt = terms[tid];

      // find the max-chain level for each dimension for this term
      if (not tt.tmd.bc_flux_.empty())
        for (int d : iindexof(num_dims))
          max_chain[d] = (tt.tmd.dim(d).is_chain()) ? (tt.tmd.dim(d).num_chain() - 1) : 0;

      for (auto &b : tt.tmd.bc_flux_)
      {
        bcs.emplace_back(std::move(b), tid, max_chain);

        if (bcs.back().is_separable() and bcs.back().is_time_non_sep()) {
          bcs_have_time_dep = true;
          for (int d : iindexof(num_dims)) {
            rassert(not tt.tmd.dim(d).is_chain(),
                    "cannot use non-separable in time boundary conditions with 1d-chains, "
                    "the purpose of the 1d chain is to pre-compute and cache entries but non-separable "
                    "data cannot be pre-computed, an md-chain must be used instead");
          }
        }
      }
    }
  }

  // set the mass, needed for the sources below
  build_mass_matrices(); // large, up to max-level
  rebuild_mass_matrices(); // small, up to the current level

  {// copy the separable sources, prepare the constant components
    std::vector<separable_func<P>> &sep = pde.sources_sep_;

    int num_sources = 0;
    for (auto const &s : sep) {
      int const dims = s.num_dims();
      rassert(dims == 0 or dims == num_dims, "incorrect dimension set for source");
      if (dims > 0) ++num_sources;
    }

    sources_md.resize(pde.sources_md_.size());
    for (size_t i = 0; i < pde.sources_md_.size(); i++) {
      sources_md[i].func = std::move(pde.sources_md_[i]);
      sources_md[i].mids = std::move(pde.sources_moments_[i]);
    }

    sources.reserve(num_sources);

    for (auto &s : sep) {
      if (s.num_dims() == 0)
        continue;

      sources.emplace_back(std::move(s));

      auto &src = sources.back();

      if (src.is_time_non_sep())
      {
        sources_have_time_dep = true;
      }
      else
      {
        assert(src.is_time_const() or src.is_time_sep());

        auto &func = src.func; // separable function shortcut

        for (int d : iindexof(num_dims)) {
          if (func.is_const(dimension_id{d})) {
            src.consts[d] = hier.get_project1d_c(func.const_at(dimension_id{d}), mass[d], d, max_level);
          } else {
            assert(func.is_fixed(dimension_id{d}));
            src.consts[d] = hier.get_project1d_f(
                [&](std::vector<P> const &x, std::vector<P> &y)->
                  void {
                    func.fixed_at(dimension_id{d})(x, y);
                  },
                mass[d], d, max_level);
          }
        }
      }
    }
  }

  prapare_kron_workspace(); // setup kronmult workspace

  // reshuffle the terms and sources across MPI ranks and GPU devices
  has_terms_ = not terms.empty();
  assign_compute_resources();

  bool has_ref_poisson = false; // check if the refinement requires Poisson moments
  if (resources.is_leader()) {
    for (moment_id const mid : pde.ref_moments_)
      has_ref_poisson |= moms.get_by_id(mid).is_electric();
    for (moment_id const mid : pde.ref_hybrid_moms_)
      has_ref_poisson |= moms.get_by_id(mid).is_electric();
  }

  // setup indexing for calling gemv() operations during source computing
  lump_sources();

  // setup properties for the interpolation plans
  set_interp_plans();

  // plan the moment logic, CPU vs. GPU, inteprolation vs. full-levels
  moment_plans(has_ref_poisson);
}

template<typename P>
void term_manager<P>::lump_sources()
{
  // prepare the workspaces for the sources
  // consider only sources that are associated with this MPI rank and not time-dependant
  // the time sources cannot use workspace to accelerate computations
  auto is_active = [&, this](auto const &src) -> bool
  {
    if constexpr (std::is_same_v<std::decay_t<decltype(src)>, source_entry<P>>) {
      if (not resources.owns(src.rec))
        return false;
      return (not src.is_time_non_sep());
    } else if constexpr (std::is_same_v<std::decay_t<decltype(src)>, boundary_entry<P>>) {
      if (not resources.owns(terms[src.term_index].rec))
        return false;
      if (src.is_separable())
        return (not src.is_time_non_sep());
      else
        return false; // non-separable bc involve interpolation and are active
    }
  };

  #ifdef ASGARD_USE_GPU
  // load the source constants onto the GPU
  for (auto &src : sources) {
    if (is_active(src)) {
      for (int d : iindexof(grid.num_dims())) {
        compute->set_device(gpu::device{src.rec.device});
        src.gpu_consts[d] = src.consts[d];
        compute->set_device(gpu::device{0});
      }
    }
  }
  #endif

  for (auto const &src : sources)
    if (is_active(src)) num_lumped++;

  for (auto const &bc : bcs)
    if (is_active(bc)) num_lumped++;

  if (not source_groups.empty()) { // set sources group by group
    int ibegin = 0, iend = 0;
    for (size_t i = 0; i < source_groups.size(); i++) {
      for (int is : indexrange(source_groups[i].source_range))
        if (is_active(sources[is]))
          sources[is].ilump = iend++;
      for (int ib : indexrange(source_groups[i].bc_range))
        if (is_active(bcs[ib]))
          bcs[ib].ilump = iend++;
      group.lump_range = irange(ibegin, iend);
      ibegin = iend;
    }
  } else { // no groups, lump everything together
    int j = 0;
    for (auto &src : sources)
      if (is_active(src)) src.ilump = j++;
    for (auto &bc : bcs)
      if (is_active(bc)) bc.ilump = j++;
  }
  sweights.reserve(num_lumped); // one weight per lumped source
}

template<typename P>
void term_manager<P>::set_interp_plans()
{
  for (int i : indexof(terms)) {
    auto &t = terms[i];
    // TODO: maybe also check if this MPI rank owns the term
    if (not t.tmd.is_interpolatory())
      continue;

    t.interplan.enable(t.tmd.is_interpolatory());

    if (t.num_chain == 1) { // single entry
      t.interplan.use_field();
    } else if (t.is_chain_link() and
                (i+1 == static_cast<int>(terms.size())
                or not terms[i+1].is_chain_link())) {
      // if part of a chain and the next term is not from the current chain
      // i.e., this is the first link in the chain
      t.interplan.use_field();
    }
    if (not t.tmd.get_interp_moments().empty()) {
      t.interplan.use_moments();
    }
    #ifdef ASGARD_USE_GPU
    if (t.tmd.is_gpu_interpolatory()) {
      t.interplan.use_gpu_func();
      if (t.interplan.uses_field() and resources.owns(t.rec))
        interp.gpu_ifield.resize(1);
    }
    #else
    rassert(not t.tmd.is_gpu_interpolatory(), "cannot use GPU interpolation without CUDA or ROCM enabled");
    #endif
  }

  bool has_field_interp = false; // interpolating from a field
  // bool has_hybrid_field_interp = false; // position-only field interpolation
  auto mark_field_interp = [&](term_entry<P> const &entry) {
    if (entry.interplan.uses_field() and not entry.interplan.uses_gpu_func()) {
      // if (entry.interplan.uses_hybrid())
      //   has_hybrid_field_interp = true;
      // else
      has_field_interp = true;
    }
  };
  auto it = terms.begin();
  while (it < terms.end())
  {
    #ifdef ASGARD_USE_MPI
    if (not resources.owns(it->rec)) {
      it += it->num_chain;
      continue;
    }
    #endif
    if (it->is_chain_start()) {
      auto const itn = it + (it->num_chain -1); // first link of the chain
      mark_field_interp(*itn);
    } else {
      mark_field_interp(*it);
    }

    it += it->num_chain;
  }

  if (has_field_interp)
    interp.ifield.resize(1);
  // if (has_hybrid_field_interp)
  //   interp.hybrid_ifield.resize(1);
}

template<typename P>
void term_manager<P>::moment_plans(bool has_ref_poisson)
{
  int const num_dims = grid.num_dims();

  // handle the moment dependencies, identify regular and interp moments for each group
  // respect the MPI and GPU distributions
  auto insert = [](std::vector<moment_id> const &s, std::vector<moment_id> &dest)
    {
      if (s.empty()) return;
      dest.insert(dest.end(), s.begin(), s.end());
    };

  auto compar_id = [](moment_id id1, moment_id id2) -> bool { return (id1() < id2()); };

  auto remove_repeated = [&](std::vector<moment_id> &vec)
    {
      if (vec.empty()) return;

      std::sort(vec.begin(), vec.end(), compar_id);
      // std::unique shuffles the vector, so the entries that need to removed appear after unique
      auto last = std::unique(vec.begin(), vec.end());
      vec.erase(last, vec.end());
    };

  bool has_poiss   = has_ref_poisson; // are there any Poisson deps
  bool has_sep_mom = false; // are there any separable moments deps

  // indexes for the term and source groups, if no groups then using only 1 index
  auto igroups = (term_groups.empty()) ? indexrange(1) : indexrange(term_groups);
  assert(term_groups.size() == source_groups.size());

  #ifdef ASGARD_USE_GPU
  // have to clean the logic of skip-interp
  // gpu-moms should keep all moments, term1d moments -> cpu_raw
  // cpu_interp -> when we have interp from the CPU
  // all-interp -> CPU or GPU interp, if not there then it will be in skip-interp
  std::array<std::vector<std::vector<moment_id>>, max_num_gpus> gpu_moms;
  std::vector<std::vector<moment_id>> cpu_raw(std::max(term_groups.size(), size_t{1}));
  std::vector<std::vector<moment_id>> cpu_interp(cpu_raw.size());
  std::vector<std::vector<moment_id>> all_interp(cpu_raw.size());
  std::vector<std::vector<moment_id>> skip_interp(cpu_raw.size());
  for (auto &r : cpu_raw) r.reserve(250);
  for (auto &r : cpu_interp) r.reserve(250);
  for (auto &r : all_interp) r.reserve(250);
  for (auto &r : skip_interp) r.reserve(250);

  for (auto &gm : gpu_moms) {
    gm.resize(std::max(term_groups.size(), size_t{1}));
    for (auto &r : gm) r.reserve(250);
  }

  for (int gid : igroups) {
    auto this_group = (term_groups.empty()) ? indexrange(terms) : indexrange(term_groups[gid]);
    for (int tid : this_group) {
      auto const &tentry = terms[tid];
      if (not resources.owns(tentry.rec)) continue;

      if (tentry.is_separable()) { // only separable terms can have 1D moment deps
        for (int d : iindexof(num_dims)) {
          if (tentry.tmd.dim(d).has_moment_ids()) {
            auto const &mids = tentry.tmd.dim(d).moment_ids();
            insert(mids, gpu_moms[tentry.rec.device][gid]);
            insert(mids, cpu_raw[gid]);
          }
        }
      } else if (tentry.interplan.uses_moments()) {
        auto const &mids = tentry.tmd.mids_;
        insert(mids, gpu_moms[tentry.rec.device][gid]);
        insert(mids, all_interp[gid]);
        if (not tentry.interplan.uses_gpu_func())
          insert(mids, cpu_interp[gid]);
      }
    }
  }
  for (int gid : igroups) {
    auto const &src = sources_md[gid];
    if (not src.is_moment() or not resources.owns(src.rec)) continue;

    auto const &mids = src.mids;
    insert(mids, gpu_moms[src.rec.device][gid]);
    insert(mids, all_interp[gid]);
    if (not src.is_gpu())
      insert(mids, cpu_interp[gid]);
  }

  for (auto &gm : gpu_moms) for (auto &vec : gm) remove_repeated(vec);
  for (auto &vec : cpu_raw) remove_repeated(vec);
  for (auto &vec : cpu_interp) remove_repeated(vec);
  for (auto &vec : all_interp) remove_repeated(vec);

  auto missing = [&](std::vector<moment_id> const &vec, moment_id mid)
      -> bool {
      return not std::binary_search(vec.begin(), vec.end(), mid, compar_id);
    };

  for (int gid : igroups) {
    for (auto const &gm : gpu_moms) {
      for (moment_id mid : gm[gid]) {
        if (missing(all_interp[gid], mid)) // not being interpolated
          skip_interp[gid].push_back(mid);
      }
    }
    remove_repeated(skip_interp[gid]);
  }

  moms.set_moment_distribution(gpu_moms, cpu_raw, cpu_interp, skip_interp);
  #endif

  // CPU logic here, have only regular and interp moments per group
  std::vector<std::vector<moment_id>> regular(std::max(term_groups.size(), size_t{1}));
  std::vector<std::vector<moment_id>> intp(regular.size());
  for (auto &r : regular) r.reserve(250);
  for (auto &r : intp) r.reserve(250);

  for (int gid : igroups) {
    auto this_group = (term_groups.empty()) ? indexrange(terms) : indexrange(term_groups[gid]);
    for (int tid : this_group) {
      auto const &tentry = terms[tid];
      if (not resources.owns(tentry.rec)) continue;

      term_md<P> const &tmd = tentry.tmd;
      has_poiss |= tmd.is_electric(moms.moments());

      if (tentry.is_separable()) { // only separable terms can have 1D moment deps
        for (int d : iindexof(num_dims)) {
          if (tmd.dim(d).has_moment_ids()) {
            auto const &mids = std::get<std::vector<moment_id>>(tmd.dim(d).extra_);
            insert(mids, regular[gid]);
            has_sep_mom = has_sep_mom or not mids.empty();
          }
        }
      } else if (tentry.interplan.uses_moments()) {
        auto const &mids = tmd.mids_;
        insert(mids, regular[gid]);
        insert(mids, intp[gid]);
      }
    }
  }
  for (int gid : igroups) {
    auto const &src = sources_md[gid];
    if (not src or not src.is_moment() or not resources.owns(src.rec)) continue;

    auto const &mids = src.mids;
    insert(mids, regular[gid]);
    insert(mids, intp[gid]);
  }
  // remove redundant entries
  for (auto &vec : regular) remove_repeated(vec);

  for (auto &vec : intp) remove_repeated(vec);

  moms.set_moment_types(regular, intp);

  if (has_poiss) {
    if (term_groups.empty())
      has_poisson_.resize(1, true); // one group, has Poisson
    else {
      // multiple groups, not all groups would have Poisson dep
      has_poisson_.resize(term_groups.size(), false);
      for (int gid : iindexof(term_groups)) {
        for (int tid : indexrange(term_groups[gid])) {
          if (not resources.owns(terms[tid].rec)) continue;

          if (terms[tid].tmd.is_electric(moms.moments())) {
            has_poisson_[gid] = true;
            break; // move to the next group
          }
        }
      }
    }
  }
  // There is a catch here. The has_poisson() logic is used to determine whether we need
  // to have a local Poisson solve and whether to update any Poisson terms at all.
  // The has_sep_moments() logic is used to determine when any of the terms change,
  // which would require updating the preconditioner even if the sparse grid is unchanged.
  // Thus, the Poisson logic considers separable and non-separable terms and excludes terms
  // not associated with this MPI rank, while the sep-mom logic considers only separable terms
  // but includes all MPI ranks, since building the preconditioner is a global MPI operation.
  // (maybe this should be "change-with-time" logic)
  if (has_sep_mom) {
    if (term_groups.empty())
      has_sep_moments_.resize(1, true);
    else {
      has_sep_moments_.resize(term_groups.size(), false); // will process groups below
      for (int gid : iindexof(term_groups)) {
        for (int tid : indexrange(term_groups[gid])) {
          if (terms[tid].is_separable()) {
            for (int d : iindexof(num_dims))
              if (terms[tid].tmd.dim(d).depends() != term_dependence::none) {
                has_sep_moments_[gid] = true;
                break;
              }
          }
        }
      }
    }
  }
}

template<typename P>
void term_manager<P>::build_const_terms(int const tid, precon_method precon, P alpha)
{
  if (terms[tid].tmd.is_interpolatory()) // skip interpolation terms
    return;

  assert(basis.pdof == hier.degree() + 1);
  assert(not terms[tid].tmd.is_chain());

  int const num_dims = grid.num_dims();

  auto &tmd = terms[tid];

  bool merging_with_interp = false;
  if ((tmd.is_chain_start() or tmd.is_chain_link())
       and (static_cast<size_t>(tid) + 1 < terms.size())
        and terms[tid + 1].is_chain_link()
         and terms[tid + 1].is_interpolatory())
  {
    // there is a potential here to merge this separable term with hier2wav
    merging_with_interp = true;
    for (int d : iindexof(num_dims))
      if (tmd.tmd.dim(d).change() != changes_with::none)
        merging_with_interp = false;
    // if the 1d terms are changing, then skip the merge
    // if everything is constant, we can merge
  }

  if (merging_with_interp)
  {
    constexpr bool merge_with_interp = true;
    terms[tid + 1].interplan.stop_hier();

    std::vector<int> id_dirs;
    id_dirs.reserve(num_dims);
    for (int d : iindexof(num_dims))
    {
      if (tmd.tmd.dim(d).change() == changes_with::time)
        continue;

      rebuild_term1d(terms[tid], d, max_level, precon, alpha, merge_with_interp);
      if (terms[tid].tmd.dim(d).is_identity())
        id_dirs.push_back(d);
    }
    // adjust the kronmult permutations using the fact that the identity directions
    // were replaced by the hier2wav matrix, which is upper hierarchical
    if (not id_dirs.empty())
      terms[tid].perm.prepad_upper(id_dirs);
  }
  else
  {
    for (int d : iindexof(num_dims))
    {
      auto const &t1d = tmd.tmd.dim(d);
      if (t1d.change() == changes_with::time)
        continue;

      int level = grid.current_level(d); // required level

      // terms that don't change should be build only once
      if (t1d.change() == changes_with::none)
        level = max_level; // build up to the max

      rebuild_term1d(terms[tid], d, level, precon, alpha);
    } // move to next dimension d
  }
}

template<typename P>
void term_manager<P>::rebuild_term1d(
    term_entry<P> &tentry, int const dim, int level, precon_method prec, P alpha, bool merge_with_interp)
{
  std::ignore = prec;
  std::ignore = alpha;

  int const n = hier.degree() + 1;
  auto &t1d   = tentry.tmd.dim(dim);

  block_diag_matrix<P> *bmass = nullptr; // mass to use for the boundary source

  // apply the mass matrix, if any
  if (tentry.num_chain < 0) {
    // member of a chain, can have unique mass matrix
    mass_md<P> const &tms = tentry.tmd.mass();
    if (tms and not tms[dim].is_identity()) {
      int const nrows = fm::ipow2(level); // needed number of rows
      if (tentry.mass[dim].nrows() != nrows) {
        build_raw_mass(dim, tms[dim], max_level, tentry.mass[dim]);
        tentry.mass[dim].spd_factorize(n);
      }
      bmass = &tentry.mass[dim];
    }
  } else if (mass[dim]) { // no chain (or last link), and there's global mass
    // global case, use the global mass matrices
    if (level == max_level) {
      bmass = &mass[dim];
    } else { // using lower level, construct lower mass matrix
      int const nrows = fm::ipow2(level); // needed number of rows
      if (lmass[dim].nrows() != nrows) {
        build_raw_mass(dim, mass_term[dim], max_level, lmass[dim]);
        lmass[dim].spd_factorize(n);
      }
      bmass = &lmass[dim];
    }
  }

  bool is_diag = t1d.is_diagonal();
  if (t1d.is_chain()) {
    rebuld_chain(tentry, dim, level, bmass, is_diag, wraw_diag, wraw_tri);
  } else {
    build_raw_mat(tentry, dim, 0, level, bmass, wraw_diag, wraw_tri);
  }

  // the build/rebuild put the result in raw_diag or raw_tri
  // if the term is identity, then there is no matrix, all the calls
  // above are needed to handle the boundary conditions
  if (t1d.is_identity()) {
    if (merge_with_interp)
      tentry.coeffs[dim] = interp.get_hier2wav();
  } else {
    if (is_diag) {
      if (merge_with_interp)
        tentry.coeffs[dim] = interp.mult_transform_h2w(hier, conn, wraw_diag, raw_diag0);
      else
        tentry.coeffs[dim] = hier.diag2hierarchical(wraw_diag, level, conn);
    } else {
      if (merge_with_interp)
        tentry.coeffs[dim] = interp.mult_transform_h2w(hier, conn, wraw_tri, raw_tri0);
      else
        tentry.coeffs[dim] = hier.tri2hierarchical(wraw_tri, level, conn);
    }
  }

  // the last interpolation stage (2wav) comes with a scaling factor
  // apply the scaling factor to the zeroth dimension
  if (merge_with_interp and dim == 0)
    tentry.coeffs[dim].scal(interp.wav_scale_h2w());

  #ifdef ASGARD_USE_GPU
  if (not tentry.coeffs[dim].empty()) { // load to the GPU
    compute->set_device(gpu::device{tentry.rec.device});
    #ifdef ASGARD_GPU_MEMGREEDY
    tentry.gpu_coeffs[dim] = tentry.coeffs[dim].data_vector();
    #else
    tentry.gpu_lcoeffs[dim].resize(level + 1);
    std::vector<P*> coeff_pntrs(level + 1, nullptr);
    for (int l = 0; l < level; l++) {
      tentry.gpu_lcoeffs[dim][l] = tentry.coeffs[dim].get_subpattern(l, conn).data_vector();
      coeff_pntrs[l] = tentry.gpu_lcoeffs[dim][l].data();
    }
    tentry.gpu_lcoeffs[dim][level] = tentry.coeffs[dim].data_vector();
    coeff_pntrs[level]             = tentry.gpu_lcoeffs[dim][level].data();

    tentry.gpu_coeffs[dim] = coeff_pntrs;
    #endif

    compute->set_device(gpu::device{0});
  }
  #endif

  // apply the mass matrices and convert to hierarchical form
  for (int b : indexrange{tentry.bc}) {
    boundary_entry<P> &bentry = bcs[b];
    if (not bentry.consts[dim].empty()) {
      // will be empty if non-flux direction and non-separable in time
      hier.transform(level, bentry.consts[dim]);
      #ifdef ASGARD_USE_GPU
      compute->set_device(gpu::device{terms[bentry.term_index].rec.device});
      bentry.gpu_consts[dim] = bentry.consts[dim];
      compute->set_device(gpu::device{0});
      #endif
    }
  }
}

template<typename P>
void term_manager<P>::build_raw_mat(
    term_entry<P> &tentry, int d, int clink, int level,
    block_diag_matrix<P> const *bmass,
    block_diag_matrix<P> &raw_diag, block_tri_matrix<P> &raw_tri)
{
  term_1d<P> &t1d = (tentry.tmd.dim(d).is_chain()) ? tentry.tmd.dim(d).chain_link(clink) : tentry.tmd.dim(d);
  assert(not t1d.is_chain());

  switch (t1d.optype())
  {
    case operation_type::volume:
      switch (t1d.depends()) {
        case term_dependence::electric_field_only:
        {
          moment_id mid_electric = moms.find_id(moment::electric(dimension_id(d), moms.num_pos()));
          if (t1d.has_rhs_const()) {
            gen_diag_cmat_pwc<P>(basis, level, moms.get_cached_level(mid_electric), raw_diag);
          } else {
            assert(t1d.has_rhs_nof());
            // using w1 as workspaces, it probably has enough space already
            size_t const n = kwork.w1.size();
            t1d.rhs(moms.get_cached_level(mid_electric), kwork.w1);
            gen_diag_cmat_pwc<P>(basis, level, kwork.w1, raw_diag);
            kwork.w1.resize(n);
          }
          break;
        }
        case term_dependence::electric_field:
          throw std::runtime_error("el-field with position depend is not done (yet)");
          break;
        case term_dependence::moment_divided_by_density:
          gen_diag_mom_over_zero<P>(basis, level, t1d.rhs_const(),
                                    moms.get_cached_level(t1d.moment_ids()[0], hier),
                                    moms.get_cached_level(t1d.moment_ids()[1], hier),
                                    raw_diag);
          break;
        case term_dependence::lenard_bernstein_coll_theta:
          switch (moms.num_vel()) {
          case 1:
            moms.cache_levels(3, hier, t1d.moment_ids());
            gen_diag_lenard_bernstein_theta<P, 1>(basis, level, t1d.rhs_const(),
                                                  t1d.moment_ids(), moms.get_cached_levels(),
                                                  raw_diag);
            break;
          case 2:
            moms.cache_levels(5, hier, t1d.moment_ids());
            gen_diag_lenard_bernstein_theta<P, 2>(basis, level, t1d.rhs_const(),
                                                  t1d.moment_ids(), moms.get_cached_levels(),
                                                  raw_diag);
            break;
          case 3:
            moms.cache_levels(7, hier, t1d.moment_ids());
            gen_diag_lenard_bernstein_theta<P, 3>(basis, level, t1d.rhs_const(),
                                                  t1d.moment_ids(), moms.get_cached_levels(),
                                                  raw_diag);
            break;
          default:
            // unreachable here
            break;
          };
          break;
        default:
          if (t1d.has_rhs_const()) {
            gen_volume_mat<P>(basis, level, t1d.rhs_const(), raw_diag);
          } else {
            assert(t1d.has_rhs_nof());
            gen_volume_mat<P>(basis, xleft[d], xright[d], level, t1d.get_rhs(), raw_rhs, raw_diag);
          }
          break;
      }
      break;
    case operation_type::div:
      if (t1d.has_rhs_const()) {
        gen_tri_cmat<P, operation_type::div, rhs_type::is_const>
          (basis, xleft[d], xright[d], level, nullptr, t1d.rhs_const(), t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      } else {
        gen_tri_cmat<P, operation_type::div, rhs_type::is_func>
          (basis, xleft[d], xright[d], level, t1d.get_rhs(), 0, t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      }
      if (t1d.penalty() != 0) {
        gen_tri_cmat<P, operation_type::penalty, rhs_type::is_const, data_mode::increment>
          (basis, xleft[d], xright[d], level, nullptr, t1d.penalty(), t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      }
      break;
    case operation_type::grad:
      if (t1d.has_rhs_const()) {
        gen_tri_cmat<P, operation_type::grad, rhs_type::is_const>
          (basis, xleft[d], xright[d], level, nullptr, t1d.rhs_const(), t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      } else {
        gen_tri_cmat<P, operation_type::grad, rhs_type::is_func>
          (basis, xleft[d], xright[d], level, t1d.get_rhs(), 0, t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      }
      if (t1d.penalty() != 0) {
        gen_tri_cmat<P, operation_type::penalty, rhs_type::is_const, data_mode::increment>
          (basis, xleft[d], xright[d], level, nullptr, t1d.penalty(), t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      }
      break;
    case operation_type::penalty:
      assert(t1d.has_rhs_const());
      gen_tri_cmat<P, operation_type::penalty, rhs_type::is_const>
        (basis, xleft[d], xright[d], level, nullptr, t1d.rhs_const(), t1d.flux(), t1d.boundary(), raw_rhs, raw_tri);
      break;
    case operation_type::robin:
      // assert(not t1d.has_rhs());
      gen_robin_cmat<P>(basis, xleft[d], xright[d], level, t1d.left_robin(), t1d.right_robin(), raw_diag);
      break;
    default: // case operation_type::identity:
      // identity, nothing to do for the matrix, but may have to do boundary conditions
      break;
  }

  if (bmass) {
    if (t1d.is_diagonal() and not t1d.is_identity())
      bmass->solve(basis.pdof, raw_diag);
    else
      bmass->solve(basis.pdof, raw_tri);
  }

  for (int b : indexrange(tentry.bc)) {
    // handle the non-separable in time, keep rhs values
    boundary_entry<P> &bentry = bcs[b];

    if (bentry.flux.chain_level(d) > clink) {
      if (tentry.flux_dim == d) {
        // careful here, chaining non-separable BC with a chain derivative term
        assert(not bentry.consts[d].empty());
        if (t1d.is_diagonal()) {
          raw_diag.inplace_gemv(basis.pdof, bentry.consts[d], t1);
        } else {
          raw_tri.inplace_gemv(basis.pdof, bentry.consts[d], t1);
        }
      }
    } else if (bentry.flux.chain_level(d) == clink) {
      // create a new entry
      if (tentry.flux_dim == d) {
        int const pdof = basis.pdof;

        int64_t const num_cells = fm::ipow2(level);
        int64_t const num_entries = pdof * num_cells;

        bentry.consts[d].resize(num_entries);

        P scale = P{1} / std::sqrt( (xright[d] - xleft[d]) / num_cells );
        if (t1d.is_penalty()) // penalty flips the sign of the boundary conditions
          scale = -scale;

        if (bentry.flux.is_left()) {
          P rhs_left  = (t1d.has_rhs_const()) ? t1d.rhs_const() : raw_rhs.vals.front();
          if (t1d.penalty() != 0)
            rhs_left *= P{1} + t1d.penalty();

          P const fc = bentry.const_for_flux_dim(dimension_id{d});
          if (fc == 0) { // non-separable in time
            // single-point value is always separable, so we can pre-compute in d-direction
            smmat::axpy(pdof, - rhs_left * scale, basis.leg_left, bentry.consts[d].data());
          } else {
            smmat::axpy(pdof, - rhs_left * scale * fc, basis.leg_left, bentry.consts[d].data());
          }
        }

        if (bentry.flux.is_right()) {
          P rhs_right = (t1d.has_rhs_const()) ? t1d.rhs_const() : raw_rhs.vals.back();

          if (t1d.penalty() != 0)
            rhs_right *= P{1} - t1d.penalty();

          P const fc = bentry.const_for_flux_dim(dimension_id{d});
          if (fc == 0) { // non-separable in time
            // single-point value is always separable, so we can pre-compute in d-direction
            smmat::axpy(pdof, rhs_right * scale, basis.leg_right,
                        bentry.consts[d].data() + num_entries - pdof);
          } else {
            smmat::axpy(pdof, rhs_right * scale * fc, basis.leg_right,
                        bentry.consts[d].data() + num_entries - pdof);
          }
        }

        if (bmass)
          bmass->solve(pdof, bentry.consts[d]);

      } else if (bentry.is_separable()) {
        // non-separable or time-dependant fluxes have no constant components to pre-compute
        if (bentry.is_time_non_sep())
          continue;

        P const dsqr = std::sqrt(xright[d] - xleft[d]);

        if (bentry.flux.func().is_const(dimension_id{d})) {
          if (t1d.has_rhs_const()) { // constant times spatially variable
            P const rconst = (t1d.is_identity()) ? 1 : t1d.rhs_const();
            bentry.consts[d] = basis.project(level, dsqr,
                                             bentry.flux.func().const_at(dimension_id{d}) * rconst);
          } else { // constant times a constant
            bentry.consts[d] = basis.project(t1d.is_diagonal(), level, dsqr,
                                             bentry.flux.func().const_at(dimension_id{d}), raw_rhs.vals);
          }
        } else {
          if (t1d.has_rhs_const()) { // product of non-consts
            // need function values, rhs is a constant
            basis.interior_quad(xleft[d], xright[d], level, raw_rhs.pnts);
            raw_rhs.vals.resize(raw_rhs.pnts.size());
            bentry.flux.func().fixed_at(dimension_id{d})(raw_rhs.pnts, raw_rhs.vals);
            bool constexpr use_interior = true;
            bentry.consts[d] = basis.project(use_interior, level, dsqr, t1d.rhs_const(), raw_rhs.vals);
          } else {
            std::vector<P> f(raw_rhs.pnts.size());
            bentry.flux.func().fixed_at(dimension_id{d})(raw_rhs.pnts, f);
            bentry.consts[d] = basis.project(t1d.is_diagonal(), level, dsqr, f, raw_rhs.vals);
          }
        }

        if (bmass)
          bmass->solve(basis.pdof, bentry.consts[d]);
      }
    } // if the bentry is associated with a higher link, then do nothing here
  }
}

template<typename P>
void term_manager<P>::build_raw_mass(int dim, term_1d<P> const &t1d, int level,
                                     block_diag_matrix<P> &raw_diag)
{
  assert(t1d.is_diagonal());
  assert(t1d.depends() == term_dependence::none);

  if (t1d.has_rhs_const()) {
    gen_volume_mat<P>(basis, level, t1d.rhs_const(), raw_diag);
  } else {
    gen_volume_mat<P>(basis, xleft[dim], xright[dim], level, t1d.get_rhs(), raw_rhs, raw_diag);
  }
}

template<typename P>
void term_manager<P>::rebuld_chain(
    term_entry<P> &tentry, int const d, int level, block_diag_matrix<P> const *bmass,
    bool &is_diag, block_diag_matrix<P> &raw_diag, block_tri_matrix<P> &raw_tri)
{
  term_1d<P> &t1d = tentry.tmd.dim(d);
  assert(t1d.is_chain());
  int const num_chain = t1d.num_chain();
  assert(num_chain > 1);

  is_diag = true;
  for (int i : iindexof(num_chain)) {
    if (t1d[i].is_tri_diag()) {
      is_diag = false;
      break;
    }
  }

  if (is_diag) { // a bunch of diag matrices, easy case
    // raw_tri will not be referenced, it's just passed in
    // using raw_diag to make the intermediate matrices, until the last one
    // the last product has to be written to raw_diag
    block_diag_matrix<P> *diag0 = &raw_diag0;
    block_diag_matrix<P> *diag1 = &raw_diag1;
    build_raw_mat(tentry, d, num_chain - 1, level, bmass, *diag0, raw_tri);
    for (int i = num_chain - 2; i > 0; i--) {
      build_raw_mat(tentry, d, i, level, bmass, raw_diag, raw_tri);
      diag1->check_resize(raw_diag);
      gemm_block_diag(basis.pdof, raw_diag, *diag0, *diag1);
      std::swap(diag0, diag1);
    }
    build_raw_mat(tentry, d, 0, level, bmass, *diag1, raw_tri);
    raw_diag.check_resize(*diag1);
    gemm_block_diag(basis.pdof, *diag1, *diag0, raw_diag);

    return;
  }

  // the final is always a tri-diagonal matrix
  // but we have to keep track of upper/lower and diagonal
  block_diag_matrix<P> *diag0 = &raw_diag0;
  block_diag_matrix<P> *diag1 = &raw_diag1;

  block_tri_matrix<P> *tri0 = &raw_tri0;
  block_tri_matrix<P> *tri1 = &raw_tri1;

  enum class fill {
    diag, tri
  };

  // here we start with either a diagonal or tri-diagonal matrix
  // and at each stage we multiply by diag/tri-matrix
  // if we start with a diagonal, we will switch to tri at some point

  fill current = (t1d.chain_back().is_diagonal()) ? fill::diag : fill::tri;
  build_raw_mat(tentry, d, num_chain - 1, level, bmass, *diag0, *tri0);

  for (int i = num_chain - 2; i > 0; i--)
  {
    build_raw_mat(tentry, d, i, level, bmass, raw_diag, raw_tri);
    // the result is in either raw_diag or raw_tri and must be multiplied and put
    // into either diag1 or tri1, then those should swap with diag0 and tri0
    if (t1d[i].is_diagonal()) { // computed a diagonal fill
      if (current == fill::diag) { // diag-to-diag
        diag1->check_resize(raw_diag);
        gemm_block_diag(basis.pdof, raw_diag, *diag0, *diag1);
        std::swap(diag0, diag1);
      } else { // multiplying diag by tri-diag
        tri1->check_resize(raw_diag);
        gemm_diag_tri(basis.pdof, raw_diag, *tri0, *tri1);
        std::swap(tri0, tri1);
      }
    } else { // computed tri matrix (upper or lower diagonal)
      if (current == fill::diag ) { // tri times diag
        tri1->check_resize(raw_tri);
        gemm_tri_diag(basis.pdof, raw_tri, *diag0, *tri1);
        std::swap(tri0, tri1);
        current = fill::tri;
      } else {
        tri1->check_resize(raw_tri);
        gemm_block_tri(basis.pdof, raw_tri, *tri0, *tri1);
        std::swap(tri0, tri1);
        current = fill::tri;
      }
    }
  }

  // last term, compute in diag1/tri1 and multiply into raw_tri
  build_raw_mat(tentry, d, 0, level, bmass, *diag1, *tri1);

  if (t1d[0].is_diagonal()) {
    // the rest must be a tri-diagonal matrix already
    // otherwise the whole chain would consist of only diagonal ones
    raw_tri.check_resize(*tri0);
    gemm_diag_tri(basis.pdof, *diag1, *tri0, raw_tri);
  } else {
    if (current == fill::diag) {
      raw_tri.check_resize(*tri1);
      gemm_tri_diag(basis.pdof, *tri1, *diag0, raw_tri);
    } else {
      raw_tri.check_resize(*tri1);
      gemm_block_tri(basis.pdof, *tri1, *tri0, raw_tri);
    }
  }

  // apply the penalty that is added to the whole chain
  if (t1d.penalty() != 0) {
    if (bmass) {
      gen_tri_cmat<P, operation_type::penalty, rhs_type::is_const>
        (basis, xleft[d], xright[d], level, nullptr, t1d.penalty(), t1d.chain_back().flux(),
          t1d.chain_back().boundary(), raw_rhs, *tri0);
      bmass->solve(basis.pdof, *tri0);
      raw_tri += *tri0;
    } else {
      // no need to worry about the mass, just add the penalty to the raw-tri
      gen_tri_cmat<P, operation_type::penalty, rhs_type::is_const, data_mode::increment>
        (basis, xleft[d], xright[d], level, nullptr, t1d.penalty(), t1d.chain_back().flux(),
          t1d.chain_back().boundary(), raw_rhs, raw_tri);
    }
  }

  if (t1d.has_robin()) {
    if (bmass) {
      gen_robin_cmat<P>
        (basis, xleft[d], xright[d], level, t1d.left_robin(), t1d.right_robin(), *diag0);
      bmass->solve(basis.pdof, *diag0);
      raw_tri += *diag0;
    } else {
      gen_robin_cmat<P>
        (basis, xleft[d], xright[d], level, t1d.left_robin(), t1d.right_robin(), raw_tri);
    }
  }

  // the penalty may yield additional work for the boundary conditions
  // the robin added matrices do not affect the boundary terms (they don't chain)
  if (t1d.penalty() == 0)
    return;

  // handle the penalty component of the boundary conditions
  std::vector<P> penwork; // extra allocation, should be rare, when having mass + builtin penalty
  for (int b : indexrange(tentry.bc)) {
    // handle the non-separable in time, keep rhs values
    boundary_entry<P> &bentry = bcs[b];

    // apply only the conditions for the bottom link
    if (bentry.flux.chain_level(d) != num_chain - 1)
      continue;

    int const pdof = basis.pdof;

    int64_t const num_cells = fm::ipow2(level);
    int64_t const num_entries = pdof * num_cells;

    if (bmass)
      penwork.reserve(num_entries);

    // for no mass, write directly into consts, else must use scratch space to invert the matrix
    P *dest = (bmass) ? penwork.data() : bentry.consts[d].data();

    assert(bentry.consts[d].size() == static_cast<size_t>(num_entries));

    P const scale = -t1d.penalty() / std::sqrt( (xright[d] - xleft[d]) / num_cells );

    if (bentry.flux.is_left()) {
      P const fc = bentry.const_for_flux_dim(dimension_id{d});
      if (fc == 0) { // non-separable in time
        smmat::axpy(pdof, -scale, basis.leg_left, dest);
      } else {
        smmat::axpy(pdof, -scale * fc, basis.leg_left, dest);
      }
    }

    if (bentry.flux.is_right()) {
      P const fc = bentry.const_for_flux_dim(dimension_id{d});
      if (fc == 0) { // non-separable in time
        smmat::axpy(pdof, scale, basis.leg_right, dest + num_entries - pdof);
      } else {
        smmat::axpy(pdof, scale * fc, basis.leg_right, dest + num_entries - pdof);
      }
    }

    if (bmass) {
      bmass->solve(pdof, dest);
      ASGARD_OMP_PARFOR_SIMD
      for (int64_t i = 0; i < num_entries; i++)
        bentry.consts[d][i] += dest[i];
    }
  }
}

template<typename P>
void term_manager<P>::assign_compute_resources()
{
// if there's no MPI or GPU, then there's nothing to do
#ifdef ASGARD_MANAGED_RESOURCES
  // measuring work in units of 1D lower/upper kron operations
  // assuming the cost is the same (it is near the same)
  // interpolation terms count all the steps and ignore the nodal-function
  // (the nodal function can be costly, especially in GPU context with data has to move)
  // terms take into account chaining

  struct work_amount {
    explicit work_amount(float v) : value(v) {}
    float value = 0;
  };

  struct work_item {
    work_item() = default;
    work_item(work_amount amount) : work(amount) {}
    work_item(work_amount amount, int id_in) : work(amount), id(id_in) {}
    work_amount work{0};
    int id = -1;
  };

  std::vector<work_item> work;
  work.reserve(terms.size() + sources.size());

  int const num_dims = grid.num_dims();

  auto get_work = [&](term_entry<P> const &tentry)
    -> work_amount {
      if (tentry.is_separable()) {
        auto const &perm      = tentry.perm;
        int const active_dims = perm.num_dimensions();

        float w = 0;
        for (int64_t i = 0; i < perm.size(); i++) {
          for (int d : iindexof(active_dims))
            w += (perm(i, d).fill == conn_fill::both) ? 2 : 1;
        }
        return work_amount{w};
      } else {
        float const w = fm::ipow2(num_dims) + 2 * num_dims;
        return work_amount{w};
      }
    };

  struct balance_manager {
    std::vector<float> workload;
    balance_manager(int num_workers) : workload(num_workers, 0) {}
    void add(int id, work_amount work) {
      workload[id] += work.value;
    }
    int lowest() { // get the id with lowest load
      int im  = 0;
      float l = workload[0];
      for (int i = 1; i < static_cast<int>(workload.size()); i++) {
        if (workload[i] < l) {
          im = i;
          l = workload[i];
        }
      }
      return im;
    }
    int lowest_back() { // get the id with lowest load, but starts from the back
      int im  = static_cast<int>(workload.size() - 1);
      float l = workload.back();
      for (int i = static_cast<int>(workload.size()) - 2; i >= 0; i--) {
        if (workload[i] < l) {
          im = i;
          l = workload[i];
        }
      }
      return im;
    }
  };

  enum class balance_mode {
    mpi_ranks, gpus
  };

  auto compute_terms_work = [&](int gid, balance_mode mode)
    -> void {
      work.resize(0); // load the new work-items

      auto const tgroup = terms_group_range(group_id{gid});
      int icurrent = tgroup.ibegin();
      while (icurrent < tgroup.iend())
      {
        auto it = terms.begin() + icurrent;

        if (mode == balance_mode::gpus and not resources.owns(it->rec)) {
          icurrent += it->num_chain;
          continue;
        }

        work_item item{get_work(*it), icurrent};
        int const num_chain = it->num_chain;
        for (int i = 1; i < num_chain; i++)
          item.work.value += get_work(terms[icurrent + i]).value;

        work.push_back(item);
        icurrent += num_chain;
      }
    };

  auto compute_src_work = [&](int gid, balance_mode mode)
    -> void {
      work.resize(0); // load the new work-items

      work_amount interp_src{2.0f * num_dims};
      if (gid == -1) {
        for (int i : iindexof(sources_md)) {
          if (mode == balance_mode::gpus and not resources.owns(sources_md[i].rec))
            continue;
          if (sources_md[i])
            work.emplace_back(interp_src, -i - 1); // negative id for interp-sources
        }
      } else {
        if ((mode == balance_mode::mpi_ranks or resources.owns(sources_md[gid].rec))
            and sources_md[gid])
          work.emplace_back(interp_src, -gid - 1);
      }

      indexrange sgroup = (gid == -1) ? indexrange(sources)
                                      : indexrange(source_groups[gid].source_range);

      for (auto is : sgroup) {
        auto const &src = sources[is];
        if (src.is_time_non_sep())
          work.emplace_back(work_amount{static_cast<float>(num_dims)}, is);
        else
          work.emplace_back(work_amount{0.1f}, is);
      }
    };

  struct balance_mode_gpu_type{};
  struct balance_mode_mpi_type{};

  auto load_balance_terms = [&](int gid, int num_workers, auto mode_var)
    -> void {
      assert(num_workers >= 1);

      using mode_type = std::decay_t<decltype(mode_var)>;
      static_assert(std::is_same_v<mode_type, balance_mode_mpi_type> or
                    std::is_same_v<mode_type, balance_mode_gpu_type>);

      constexpr balance_mode mode =
        (std::is_same_v<mode_type, balance_mode_mpi_type>)
          ? balance_mode::mpi_ranks : balance_mode::gpus;

      compute_terms_work(gid, mode);

      // consider cases: num_workers == 1 or num_workers > 1
      if (num_workers == 1) {
        // if using only 1 worker, put it all in one place regardless of the gid
        if (mode == balance_mode::gpus) {
          for (auto &item : work)
            terms[item.id].rec.device = 0;
        } else {
          for (auto &item : work)
            terms[item.id].rec.group = 0; // maybe redundant
        }
        return;
      }

      balance_manager load{num_workers};

      for (auto const &item : work) {
        if (terms[item.id].tmd.is_electric(moms.moments())) {
          terms[item.id].rec.device = 0;
          load.add(0, item.work);
        }
      }

      for (auto const &item : work) {
        if (not terms[item.id].tmd.is_electric(moms.moments())) {
          int const worker = load.lowest();
          if constexpr (mode == balance_mode::gpus)
            terms[item.id].rec.device = worker;
          else
            terms[item.id].rec.group = worker;
          load.add(worker, item.work);
        }
      }
    };

  auto load_balance_src = [&](int gid, int num_workers, auto mode_var)
    -> void {
      assert(num_workers >= 1);

      using mode_type = std::decay_t<decltype(mode_var)>;
      static_assert(std::is_same_v<mode_type, balance_mode_mpi_type> or
                    std::is_same_v<mode_type, balance_mode_gpu_type>);

      constexpr balance_mode mode =
        (std::is_same_v<mode_type, balance_mode_mpi_type>)
          ? balance_mode::mpi_ranks : balance_mode::gpus;

      compute_src_work(gid, mode);

      // consider cases: num_workers == 1 or num_workers > 1
      if (num_workers == 1) {
        // if using only 1 worker, put it all in one place regardless of the gid
        if (mode == balance_mode::gpus) {
          for (auto &item : work)
            if (item.id >= 0)
              sources[item.id].rec.device = 0;
            else
              sources_md[std::abs(item.id + 1)].rec.device = 0;
        } else {
          for (auto &item : work)
            if (item.id >= 0)
              sources[item.id].rec.group = 0;
            else
              sources_md[std::abs(item.id + 1)].rec.group = 0;
        }
        return;
      }

      balance_manager load{num_workers};

      for (auto const &item : work) {
        if (item.id < 0 and sources_md[std::abs(item.id + 1)].is_electric(moms.moments())) {
          if constexpr (mode == balance_mode::gpus)
            sources_md[std::abs(item.id + 1)].rec.device = 0;
          else
            sources_md[std::abs(item.id + 1)].rec.group = 0;
          load.add(0, item.work);
        }
      }

      for (auto const &item : work) {
        int const worker = load.lowest_back();
        if (item.id >= 0) {
          if constexpr (mode == balance_mode::gpus)
            sources[item.id].rec.device = worker;
          else
            sources[item.id].rec.group = worker;
        } else if (not sources_md[std::abs(item.id + 1)].is_electric(moms.moments())) {
          if constexpr (mode == balance_mode::gpus)
            sources_md[std::abs(item.id + 1)].rec.device = worker;
          else
            sources_md[std::abs(item.id + 1)].rec.group = worker;
        }
        load.add(worker, item.work);
      }
    };

  int const num_ranks = std::max(resources.num_ranks(), 1);
  int const num_gpus  = std::max(compute->num_gpus(), 1);

  if (term_groups.empty()) {
    load_balance_terms(-1, num_ranks, balance_mode_mpi_type{});
    load_balance_terms(-1, num_gpus, balance_mode_gpu_type{});
    load_balance_src(-1, num_ranks, balance_mode_mpi_type{});
    load_balance_src(-1, num_gpus, balance_mode_gpu_type{});
  } else {
    for (int gid = 0; gid < static_cast<int>(term_groups.size()); gid++) {
      load_balance_terms(gid, num_ranks, balance_mode_mpi_type{});
      load_balance_terms(gid, num_gpus, balance_mode_gpu_type{});
      load_balance_src(gid, num_ranks, balance_mode_mpi_type{});
      load_balance_src(gid, num_gpus, balance_mode_gpu_type{});
    }
  }

  // mark all chains to make sure they go together
  // check whether there are any terms
  has_terms_ = false;
  {
    auto it = terms.begin();
    while (it < terms.end()) {
      if (resources.owns(it->rec))
        has_terms_ = true;

      if (it->num_chain > 1) {
        for (int i = 0; i < it->num_chain; i++)
          (it + i)->rec = it->rec;
      }
      it += it->num_chain;
    }
  }

  bool has_sources = false;
  for (auto const &s : sources)
    if (resources.owns(s.rec))
      has_sources = true;
  for (auto const &s : sources_md)
    if (!!s and resources.owns(s.rec))
      has_sources = true;

  if (not terms.empty() and resources.num_ranks() > 1 and not has_terms_ and not has_sources) {
    // if the PDE has some terms, e.g., some testing PDEs don't,
    // and if there are multiple MPI ranks, yet some ranks have no terms
    // that means there are more ranks then terms and we should print a warning
    std::cerr << " -- warning: the number of MPI ranks exceeds the number of terms and sources,"
              << " the likely outcome is performance degradation" << std::endl;
  }

  bool constexpr print_dist = false;
  if constexpr (print_dist) {
    #ifdef ASGARD_USE_MPI
    if (mpi::is_world_rank(0))
    #else
    if (true)
    #endif
    {
      std::cout << "\n";
      for (auto const &t : terms)
        std::cout << " term to rank: " << t.rec.group << "  gpu: " << t.rec.device << "  chain num = " << t.num_chain << '\n';

      std::cout << "\n";
      for (auto const &s : sources)
        std::cout << " source to rank: " << s.rec.group << "  gpu: " << s.rec.device << '\n';

      std::cout << "\n";
      for (auto const &s : sources_md)
        if (s.func)
          std::cout << " source-md to rank: " << s.rec.group << "  gpu: " << s.rec.device << '\n';
        else
          std::cout << " source-md: inactive\n";

      std::cout << "\n";
    }
  }

#endif
}

#ifdef ASGARD_ENABLE_DOUBLE
template struct term_entry<double>;
template struct term_manager<double>;
#endif

#ifdef ASGARD_ENABLE_FLOAT
template struct term_entry<float>;
template struct term_manager<float>;
#endif

}

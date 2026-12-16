#pragma once

#include "asgard_interp.hpp"

namespace asgard
{

//! holds data associated with with either a source term of boundary condition
template<typename P>
struct source_entry
{
  //! default source entry, must be reinitialized before use
  source_entry() = default;
  //! new source entry
  explicit source_entry(separable_func<P> f) : func(std::move(f)) {}

  //! resource (GPU/MPI-rank) assigned to this source
  resource rec;

  bool is_time_const() const { return func.is_time_const(); }
  bool is_time_sep() const { return func.is_time_sep(); }
  bool is_time_non_sep() const { return func.is_time_non_sep(); }

  //! if the function is separable or time-dependent, handle the extra data
  separable_func<P> func;

  //! vector for the current grid
  std::vector<P> val;
  //! constant components of the source vector
  std::array<std::vector<P>, max_num_dimensions> consts;
  //! index if lumped with other sources
  int ilump = -1;

  //! computes approximate memory usage by the object
  size_t used_bytes() const {
    size_t t = val.size() * sizeof(P);
    for (auto const &v : consts) t += v.size() * sizeof(P);
    return t;
  }

  #ifdef ASGARD_USE_GPU
  //! constant components on the gpu
  std::array<gpu::vector<P>, max_num_dimensions> gpu_consts;
  //! vector for the current grid
  gpu::vector<P> gpu_val;
  #endif
};

//! holds the data for an interpolatory source entry
template<typename P>
struct source_entry_interp
{
  //! resource (GPU/MPI-rank) assigned to this source
  resource rec;

  //! calls the moment variant, if set for moments
  void operator() (int64_t const num, P t, P const x[], momentset_gpu<P> const &moments,
                   int const cells[], P vals[]) const
  {
    assert(is_gpu());
    std::visit([&](auto const &f) -> void {
        using ftype = std::decay_t<decltype(f)>;
        if constexpr (std::is_same_v<ftype, md_gpu_mom_idx_func<P>>)
          f(num, t, x, moments, cells, vals);
        else if constexpr (std::is_same_v<ftype, md_gpu_mom_func<P>>)
          f(num, t, x, moments, vals);
        else if constexpr (std::is_same_v<ftype, md_gpu_func<P>>)
          f(num, t, x, vals);
      }, func);
  }
  //! calls the moment+indexes variant
  void operator() (P t, vector2d<P> const &x, momentset<P> const &moments,
                  std::vector<int> const &indexes, std::vector<P> &vals) const
  {
    assert(not is_gpu());
    std::visit([&](auto const &f) -> void {
        using ftype = std::decay_t<decltype(f)>;
        if constexpr (std::is_same_v<ftype, md_mom_idx_func<P>>)
          f(t, x, moments, indexes, vals);
        else if constexpr (std::is_same_v<ftype, md_mom_func<P>>)
          f(t, x, moments, vals);
        else if constexpr (std::is_same_v<ftype, md_func<P>>)
          f(t, x, vals);
      }, func);
  }

  //! indicates whether the entry contains a moment function
  bool is_moment() const {
    return std::visit([](auto const &v) -> bool {
        return uses_moments<std::decay_t<decltype(v)>>;
    }, func);
  }
  //! indicates whether the entry contains a moment function
  bool is_gpu() const {
    return std::visit([](auto const &v) -> bool {
        return uses_gpu<std::decay_t<decltype(v)>>;
    }, func);
  }
  //! indicates whether the entry contains a hybrid interpolation function
  bool is_hybrid() const {
    return (std::holds_alternative<md_mom_idx_func<P>>(func)
            or std::holds_alternative<md_gpu_mom_idx_func<P>>(func));
  }
  //! indicates whether the entry contains any function of any kind
  operator bool () const { return not std::holds_alternative<std::monostate>(func); }
  //! return true if the term uses the electric field
  bool is_electric(moments_list const &moments) const {
    for (moment_id const &mid : mids)
      if (moments[mid].is_electric()) return true;
    return false;
  }
  //! interpolatory function for the source entry
  md_source_func<P> func;
  //! moments for the source entry, if any
  std::vector<moment_id> mids;
};

/*!
 * \brief Manages the terms and matrices, also holds the mass-matrices and kronmult-workspace
 *
 * This is the core of the spatial discretization of the terms.
 */
template<typename P>
struct boundary_entry {
  //! default source entry, must be reinitialized before use
  boundary_entry() = default;
  //! create a new source entry
  boundary_entry(boundary_flux<P> f, int id, std::array<int, max_num_dimensions> const &max_chain)
    : flux(std::move(f)), term_index(id)
  {
    // if chains are set to max-level, find the actual max-level
    for (int d : iindexof(max_num_dimensions))
      if (flux.chain_level(d) == -1)
        flux.chain_level(d) = max_chain[d];
  }
  //! defines the flux, moved out of the term
  boundary_flux<P> flux;

  //! true if the flux is separable
  bool is_separable() const { return flux.is_separable(); }

  // those apply only to separable boundary conditions
  bool is_time_const() const { return flux.func().is_time_const(); }
  bool is_time_sep() const { return flux.func().is_time_sep(); }
  bool is_time_non_sep() const { return flux.func().is_time_non_sep(); }

  P const_for_flux_dim(dimension_id dim_id) const {
    if (is_separable())
      return flux.func().const_at(dim_id);
    else
      return 1; // using 1 in the flux dimension
  }

  //! vector for the current grid
  std::vector<P> val;
  //! constant components of the source vector
  std::array<std::vector<P>, max_num_dimensions> consts;
  //! the term associated with this boundary entry
  int term_index = -1;
  //! index if lumped with other sources
  int ilump = -1;

  #ifdef ASGARD_USE_GPU
  //! constant components on the gpu
  std::array<gpu::vector<P>, max_num_dimensions> gpu_consts;
  //! vector for the current grid
  gpu::vector<P> gpu_val;
  #endif
};

/*!
 * \brief Combines information about regular and boundary source groups
 */
struct group_combo {
  //! range for the regular sources
  irange source_range;
  //! boundary sources range
  irange bc_range;
  //! number of sources lumped into a gemv
  irange lump_range;
};

}

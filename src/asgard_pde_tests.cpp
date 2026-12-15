#include "asgard_test_macros.hpp"

using namespace asgard;

template<typename P>
void test_separable_func() {
  current_test<P> name_("separable_func");

  auto ft1 = [](std::vector<P> const &x, P t, std::vector<P> &fx)
        -> void {
      tassert(x.size() == fx.size());
      for (size_t i = 0; i < x.size(); i++)
        fx[i] = t * std::sin(x[i]);
    };
  auto ft2 = [](std::vector<P> const &x, P t, std::vector<P> &fx)
        -> void {
      tassert(x.size() == fx.size());
      for (size_t i = 0; i < x.size(); i++)
        fx[i] = t * std::cos(x[i]);
    };
  auto f1 = [](std::vector<P> const &x, std::vector<P> &fx)
        -> void {
      tassert(x.size() == fx.size());
      for (size_t i = 0; i < x.size(); i++)
        fx[i] = std::sin(x[i]);
    };
  auto f2 = [](std::vector<P> const &x, std::vector<P> &fx)
        -> void {
      tassert(x.size() == fx.size());
      for (size_t i = 0; i < x.size(); i++)
        fx[i] = std::cos(x[i]);
    };

  auto ft = [](P t) -> P { return t * t; };

  {
    separable_func<P> func;
    tassert(func.num_dims() == 0);
  }{
    separable_func<P> func(std::vector<svector_func1d<P>>{ft1, ft2});
    tassert(func.num_dims() == 2);
    tassert(func.is_valid());
    for (int d = 0; d < 2; d++) {
      tassert(not func.is_const(dimension_id{d}));
      tassert(not func.is_fixed(dimension_id{d}));
      tassert(func.is_time_dep(dimension_id{d}));

      svector_func1d<P> const &f = func.time_dep_at(dimension_id{d});
      std::ignore = f;
    }
    tassert(func.is_time_non_sep());
    tassert(not func.is_time_sep());
    tassert(not func.is_time_const());

    func.set(dimension_id{0}, 3);
    tassert(func.is_const(dimension_id{0}));
    tassert(func.is_time_dep(dimension_id{1}));
    tassert(func.is_valid());
  }{
    separable_func<P> func(std::vector<sfixed_func1d<P>>{f1, f2});
    tassert(func.num_dims() == 2);
    tassert(func.is_valid());
    for (int d = 0; d < 2; d++) {
      tassert(not func.is_const(dimension_id{d}));
      tassert(func.is_fixed(dimension_id{d}));
      tassert(not func.is_time_dep(dimension_id{d}));

      sfixed_func1d<P> const &f = func.fixed_at(dimension_id{d});
      std::ignore = f;
    }
    tassert(not func.is_time_non_sep());
    tassert(func.is_time_sep());
    tassert(func.is_time_const());

    func.set(dimension_id{0}, 3);
    tassert(func.is_const(dimension_id{0}));
    tassert(func.is_fixed(dimension_id{1}));
    tassert(func.is_valid());

    func.set(dimension_id{1}, ft1);
    tassert(func.is_time_dep(dimension_id{1}));
    std::cerr << "<generating 1 error message>\n";
    tassert(not func.is_valid());
  }{
    separable_func<P> func(std::vector<sfixed_func1d<P>>{f1, f2}, ft);
    tassert(func.num_dims() == 2);
    tassert(func.is_valid());
    for (int d = 0; d < 2; d++) {
      tassert(not func.is_const(dimension_id{d}));
      tassert(func.is_fixed(dimension_id{d}));
      tassert(not func.is_time_dep(dimension_id{d}));

      sfixed_func1d<P> const &f = func.fixed_at(dimension_id{d});
      std::ignore = f;
    }
    tassert(not func.is_time_non_sep());
    tassert(func.is_time_sep());
    tassert(not func.is_time_const());
  }{
    separable_func<P> func(std::vector<P>{3, 4, 5});
    tassert(func.num_dims() == 3);
    tassert(func.is_valid());
    for (int d = 0; d < 3; d++) {
      tassert(func.is_const(dimension_id{d}));
      tassert(not func.is_fixed(dimension_id{d}));
      tassert(not func.is_time_dep(dimension_id{d}));

      P const &f = func.const_at(dimension_id{d});
      tassert(f == static_cast<P>(d + 3));
    }
    tassert(not func.is_time_non_sep());
    tassert(func.is_time_sep());
    tassert(func.is_time_const());
  }{
    separable_func<P> func(std::vector<P>{3, 4, 5}, ft);
    tassert(func.num_dims() == 3);
    tassert(func.is_valid());
    for (int d = 0; d < 3; d++) {
      tassert(func.is_const(dimension_id{d}));
      tassert(not func.is_fixed(dimension_id{d}));
      tassert(not func.is_time_dep(dimension_id{d}));

      P const &f = func.const_at(dimension_id{d});
      tassert(f == static_cast<P>(d + 3));
    }
    tassert(not func.is_time_non_sep());
    tassert(func.is_time_sep());
    tassert(not func.is_time_const());
  }{
    auto func = separable_func<P>::const_one(number_of_dimensions{4});
    static_assert(std::is_same_v<separable_func<P>, decltype(func)>);
    tassert(func.num_dims() == 4);
    tassert(func.is_valid());
    for (int d = 0; d < 4; d++) {
      tassert(func.is_const(dimension_id{d}));
      tassert(not func.is_fixed(dimension_id{d}));
      tassert(not func.is_time_dep(dimension_id{d}));

      P const &f = func.const_at(dimension_id{d});
      tassert(f == static_cast<P>(1));
    }
    tassert(not func.is_time_non_sep());
    tassert(func.is_time_sep());
    tassert(func.is_time_const());
  }
}

template<typename TestType>
void test_bookkeeping() {
  {
    current_test<TestType> name_("pde_functions");
    // compile time tests for the traits
    static_assert(not uses_moments<md_func<TestType>>);
    static_assert(not uses_moments<md_gpu_func_f<TestType>>);
    static_assert(uses_moments<md_mom_func<TestType>>);
    static_assert(uses_moments<md_mom_func_f<TestType>>);
    static_assert(uses_moments<md_gpu_mom_func<TestType>>);
    static_assert(uses_moments<md_gpu_mom_func_f<TestType>>);

    static_assert(not uses_gpu<md_func_f<TestType>>);
    static_assert(not uses_gpu<md_mom_func<TestType>>);
    static_assert(uses_gpu<md_gpu_func<TestType>>);
    static_assert(uses_gpu<md_gpu_func_f<TestType>>);
    static_assert(uses_gpu<md_gpu_mom_func<TestType>>);
    static_assert(uses_gpu<md_gpu_mom_func_f<TestType>>);
  }
  {
    current_test<TestType> name_("pde_domain");
    tassert(pde_domain<TestType>(1).num_dims() == 1);
    tassert(pde_domain<TestType>(2).num_dims() == 2);
    tassert(pde_domain<TestType>(2).num_pos() == 0);
    tassert(pde_domain<TestType>(3).num_vel() == 0);
    tassert(pde_domain<TestType>(1).length(0) == TestType{1});
    tassert(pde_domain<TestType>(1).name(0) == std::string("x1"));
    tassert(pde_domain<TestType>(4).name(3) == std::string("x4"));

    terror_message(pde_domain<TestType>(-3),
                   "pde_domain created with zero or negative dimensions");
    terror_message(pde_domain<TestType>(max_num_dimensions + 1),
                   "pde_domain created with too many dimensions, max is 6D");

    tassert(pde_domain<TestType>({{0, 2}, {-2, 1}}).length(0) == TestType{2});
    tassert(pde_domain<TestType>({{0, 2}, {-2, 1}}).xleft(1) == TestType{-2});
    tassert(pde_domain<TestType>({{0, 2}, {-2, 1}}).length(1) == TestType{3});
    tassert(pde_domain<TestType>({{0, 2}, {-2, 1}}).xright(0) == TestType{2});

    terror_message(pde_domain<TestType>({{0, 1}, {6, -6}}),
                   "domain_range specified with negative length");

    pde_domain<TestType> dom(3);
    terror_message(dom.set({{0, 1}, {-6, 6}}),
                   "provided number of domain_range entries does not match the number of dimensions");
    dom.set({{0, 1}, {-6, 6}, {-4, 4}});
    tassert(dom.length(2) == TestType{8});

    terror_message(dom.set_names({"d1", "d2"}),
                   "provided number of names does not match the number of dimensions");
    dom.set_names({"d1", "d2", "d3"});
    tassert(dom.name(1) == std::string("d2"));
  }

  auto rhs = [](std::vector<TestType> const &, std::vector<TestType> &) -> void {};
  auto mhs = [](std::vector<TestType> const &x, std::vector<TestType> &fx)
    -> void {
      for (auto i : indexof(x))
        fx[i] = 2 * x[i];
    };

  {
    current_test<TestType> name_("term identity");
    term_1d<TestType> ptI1;
    tassert(ptI1.is_identity());
    tassert(ptI1.is_diagonal());
    tassert(not ptI1.is_tri_diag());
    term_1d<TestType> ptI2 = term_identity{};
    tassert(ptI2.is_identity());
  }
  {
    current_test<TestType> name_("term volume");
    term_1d<TestType> ptM = term_volume<TestType>{3.5};
    tassert(not ptM.is_identity());
    tassert(ptM.is_diagonal());
    tassert(not ptM.is_tri_diag());
    tassert(ptM.rhs_const() == 3.5);
    tassert(not term_1d<TestType>(term_volume<TestType>{rhs}).has_rhs_const());
    tassert(not term_1d<TestType>(term_volume<TestType>{rhs}).has_rhs_f());
    tassert(term_1d<TestType>(term_volume<TestType>{rhs}).has_rhs_nof());
  }
  {
    current_test<TestType> name_("term div");
    term_1d<TestType> ptD = term_div<TestType>{mhs, flux_type::upwind, boundary_type::bothsides};
    tassert(not ptD.is_identity());
    tassert(ptD.is_div());
    tassert(ptD.optype() == operation_type::div);
    tassert(ptD.is_tri_diag());
    tassert(not ptD.is_diagonal());
    tassert(ptD.flux() == flux_type::upwind);
    std::vector<TestType> x = {1, 2, 3}, fx(3);
    ptD.rhs(x, fx);
    tassert(fm::diff_inf(fx, std::vector<TestType>{2, 4, 6}) == 0);
  }
  {
    current_test<TestType> name_("term grad");
    term_1d<TestType> ptG = term_grad<TestType>{mhs, flux_type::downwind, boundary_type::none};
    tassert(not ptG.is_identity());
    tassert(ptG.is_grad());
    tassert(ptG.optype() == operation_type::grad);
    tassert(ptG.is_tri_diag());
    tassert(not ptG.is_diagonal());
    tassert(ptG.flux() == flux_type::upwind); // grad swaps the fluxes
    std::vector<TestType> x = {-1, 5, 2}, fx(3);
    ptG.get_rhs()(x, fx);
    tassert(fm::diff_inf(fx, std::vector<TestType>{-2, 10, 4}) == 0);
  }
  {
    current_test<TestType> name_("term penalty");
    term_1d<TestType> ptP = term_penalty<TestType>{11, flux_type::central, boundary_type::left};
    tassert(ptP.is_penalty());
    tassert(ptP.optype() == operation_type::penalty);
    tassert(ptP.is_tri_diag());
    tassert(not ptP.is_diagonal());
    tassert(ptP.flux() == flux_type::central);
    tassert(ptP.has_rhs_const());
    tassert(not ptP.has_rhs_f());
    tassert(not ptP.has_rhs_nof());
    tassert(ptP.rhs_const() == 11);
  }
  {
    current_test<TestType> name_("term robin");
    term_1d<TestType> ptR = term_robin{7, 9};
    tassert(ptR.is_robin());
    tassert(ptR.optype() == operation_type::robin);
    tassert(not ptR.is_tri_diag());
    tassert(ptR.is_diagonal());
    // tassert(not ptR.has_rhs());
    tassert(ptR.left_robin() == 7);
    tassert(ptR.right_robin() == 9);
  }
  {
    current_test<TestType> name_("term chain 1d");
    term_1d<TestType> ptD = term_div<TestType>{1, flux_type::upwind, boundary_type::periodic};
    term_1d<TestType> chain({ptD, });
    tassert(not chain.is_identity());
    tassert(not chain.is_chain());
    tassert(chain.is_div());

    term_1d<TestType> chain1({ptD, ptD});
    tassert(chain1.is_chain());
    terror_message(term_1d<TestType>({ptD, chain1}),
                   "cannot create a chain-of-chains of term1d");
  }
  {
    current_test<TestType> name_("term 2 instances");
    term_1d<TestType> ptI;
    tassert(term_1d<TestType>({ptI, ptI}).is_identity());
    tassert(not term_1d<TestType>({ptI, ptI}).is_chain());

    term_1d<TestType> ptD = term_div<TestType>{mhs, flux_type::upwind, boundary_type::bothsides};
    term_1d<TestType> ptG = term_div<TestType>{mhs, flux_type::downwind, boundary_type::bothsides};

    tassert(not term_1d<TestType>({ptI, ptD}).is_chain());
    tassert(term_1d<TestType>({ptI, ptD}).is_div());
    tassert(not term_1d<TestType>({ptD, ptI}).is_chain());
    tassert(term_1d<TestType>({ptD, ptI}).is_div());

    tassert(term_1d<TestType>({ptD, ptG}).is_chain());
    tassert(term_1d<TestType>({ptD, ptG}).num_chain() == 2);

    terror_message(term_1d<TestType>({ptD, ptD, ptD}),
                   "cannot chain more than two non-central fluxes");

    term_1d<TestType> ptC = term_div<TestType>{mhs, flux_type::central};
    terror_message(term_1d<TestType>({ptC, ptC}),
                   "cannot chain two central fluxes together");
    terror_message(term_1d<TestType>({ptC, ptD}),
                   "cannot chain a central flux with a side flux");
  }
  {
    current_test<TestType> name_("term_1d - extras");
    term_1d<TestType> ptI;
    term_1d<TestType> ptM = term_volume<TestType>(3);
    term_1d<TestType> ptD = term_div<TestType>{mhs, flux_type::upwind, boundary_type::bothsides};
    term_1d<TestType> ptG = term_grad<TestType>{mhs, flux_type::downwind, boundary_type::bothsides};
    term_1d<TestType> ptGc = term_grad<TestType>{3.5, flux_type::central, boundary_type::bothsides};

    tassert(term_1d<TestType>({ptI, ptD, ptM}).num_chain() == 2);
    tassert(term_1d<TestType>({ptG, ptI, ptM, ptD, ptM}).num_chain() == 4);
    tassert(term_1d<TestType>({ptGc, ptM}).num_chain() == 2);

    term_1d<TestType> chain({ptI, ptG, ptM, ptD, ptM});
    tassert(chain[0].optype() == operation_type::grad);
    tassert(chain.chain_link(1).optype() == operation_type::volume);
    tassert(chain[2].optype() == operation_type::div);
    tassert(chain[3].optype() == operation_type::volume);
  }
  {
    current_test<TestType> name_("term_md");
    term_1d<TestType> ptI = term_identity{};
    term_1d<TestType> ptM = term_volume<TestType>{3.5};

    tassert(term_md<TestType>({ptM, ptI}).num_dims() == 2);
    tassert(term_md<TestType>({ptM, ptI}).term_mode() == term_md<TestType>::mode::separable);

    terror_message(term_md<TestType>({ptI, ptI}),
                   "cannot create term_md with all terms being identities");

    std::vector<term_1d<TestType>> tlist = {ptI, ptI};
    terror_message(term_md<TestType>(tlist),
                   "cannot create term_md with all terms being identities");

    term_md<TestType> t1({ptM, ptI});
    tassert(term_md<TestType>({t1, t1}).term_mode() == term_md<TestType>::mode::chain);
    tassert(term_md<TestType>({t1, t1}).num_dims() == 2);
    tassert(term_md<TestType>({t1, t1, t1}).num_chain() == 3);

    term_md<TestType> t2({ptI, ptI, ptM});
    tassert(term_md<TestType>({t2, t2}).num_dims() == 3);
    terror_message(term_md<TestType>({t1, t2}),
                   "inconsistent dimension of terms in the chain");

    std::vector<term_1d<TestType>> ptc = {ptI, ptI, ptI};
    for (int i = 0; i < 3; i++)
    {
      ptc[i] = ptM;
      term_md<TestType> tm(ptc);
      tassert(tm.num_dims() == 3);
      tassert(tm.term_mode() == term_md<TestType>::mode::separable);
      ptc[i] = ptI;
    }

    term_md<TestType> tc({t1, t1});
    tassert(tc.is_chain());
    terror_message(term_md<TestType>({t1, tc}),
                   "recursive chains (chain with chains) of term_md are not supported");

    terror_message(t1.set_num_dimensions(3), "wrong number of dimensions of separable term");
    terror_message(tc.set_num_dimensions(3), "wrong number of dimensions of separable term in a chain");
    tc.set_num_dimensions(2);
  }
}

template<typename TestType>
void test_pde_class() {
  {
    current_test<TestType> name_("pde empty");
    pde_scheme<TestType> empty_pde;
    tassert(not empty_pde);
    prog_opts opts;
    opts.degree = 4;
    opts.start_levels = {3,};
    pde_domain<TestType> domain({{1, 3}, {-1, 6}});
    pde_scheme<TestType> pde(opts, std::move(domain));
    tassert(!!pde);
    tassert(pde.domain().length(1) == TestType{7});
    tassert(!!pde.options().degree);
    tassert(pde.options().degree.value() == 4);

    tassert(pde.num_terms() == 0);
    tassert(pde.degree() == 4);
  }
  {
    current_test<TestType> name_("pde error checking");
    pde_domain<TestType> domain({{1, 3}, {-1, 6}});
    terror_message(pde_scheme<TestType>(make_opts(""), domain),
                   "must specify start levels for the grid");

    prog_opts opts = make_opts("-d 1");
    opts.start_levels = {3, 4, 5};
    terror_message(pde_scheme<TestType>(opts, domain),
                   "the starting levels must include either a single entry indicating");

    opts.start_levels = {3, 4};
    opts.max_levels   = {3, 4, 5};
    terror_message(pde_scheme<TestType>(opts, domain),
                   "the max levels must include either a single entry indicating");

    terror_message(pde_scheme<TestType>(make_opts("-l 3"), domain),
                   "must provide a polynomial degree with -d");

    pde_scheme<TestType> pde(make_opts("-d 1 -l 3"), domain);

    auto fixed = [](std::vector<TestType> const &, std::vector<TestType> &) -> void {};
    auto vecf  = [](std::vector<TestType> const &, TestType, std::vector<TestType> &) -> void {};
    auto timef = [](TestType t) -> TestType { return t; };

    terror_message(pde.add_initial(separable_func<TestType>({fixed, fixed, fixed })),
                   "incorrect dimension for separable function added as initial condition")
    terror_message(pde.add_source(separable_func<TestType>({fixed, })),
                   "invalid dimension for the added source")

    pde.add_initial(separable_func<TestType>({fixed, fixed, }, timef));

    std::cerr << "<generating some error messages - this is OK to ignore>\n";
    { // adding time-non-separable on what is supposed to be separable in time
      separable_func<TestType> f1({fixed, fixed, }, timef);
      f1.set(dimension_id{0}, vecf);
      terror_message(pde.add_source(f1), "invalid separable function added as source");
    }
    { // adding time component on what is supposed to be time-non-separable
      separable_func<TestType> f1({vecf, vecf, });
      f1.set_time(timef);
      terror_message(pde.add_source(f1), "invalid separable function added as source");
    }
    { // testing initial conditions
      separable_func<TestType> f1({vecf, vecf, });
      f1.set_time(timef);
      terror_message(pde.add_initial(f1), "invalid separable function for initial condition");
    }
  }
  {
    current_test<TestType> name_("pde constructors");
    prog_opts opts = make_opts("-l 3 -d 1");
    pde_domain<TestType> domain({{1, 3}, {-1, 6}});
    pde_scheme<TestType> pde(opts, std::move(domain));
    tassert(pde.mass().dim(0).is_identity());
    tassert(pde.mass().dim(1).is_identity());
    tassert(pde.mass().is_identity());
    terror_message(pde.set_mass(mass_md<TestType>{2}),
                   "the mass term must be separable");
    pde.set_mass(mass_md<TestType>{term_volume{2}, term_volume{3}});
    tassert(not pde.mass().dim(0).is_identity());
    tassert(pde.mass().dim(0).rhs_const() == 2);
    tassert(not pde.mass().dim(1).is_identity());
    tassert(pde.mass().dim(1).rhs_const() == 3);
  }
  {
    current_test<TestType> name_("pde imex methods");
    prog_opts opts = make_opts("-l 2 -d 1 -s imex2");
    tassert(opts.step_method);
    tassert(opts.step_method.value() == time_method::imex2);
    pde_scheme<TestType> pde(opts, pde_domain<TestType>(2));
    pde.set(imex_implicit_group{2}, imex_explicit_group{5});
    tassert(pde.imex_im().gid == 2);
    tassert(pde.imex_ex().gid == 5);
    tassert(group_id{2} == group_id{2});
    tassert(not (group_id{2} == group_id{3}));
    tassert(group_id::all().gid < 0); // all cannot be a valid vector index, any negative will work
  }
  {
    current_test<TestType> name_("pde moments");
    prog_opts opts = make_opts("-l 2 -d 1");
    pde_domain<TestType> domain(position_dims{0}, velocity_dims{2});
    pde_scheme<TestType> pde(opts, domain);
    auto id0 = pde.register_moment({0, 1});
    auto id1 = pde.register_moment({1, 1});
    static_assert(std::is_same_v<decltype(id0), moment_id>);
    tassert(id0() == 0);
    tassert(id1() == 1);
    tassert(pde.moments().size() == 2);
    group_id const gid1{ pde.new_term_group() };
    tassert(pde.moments(gid1).size() == 2);
    group_id const gid2{ pde.new_term_group() };
    auto id2 = pde.register_moment({2, 1});
    auto id3 = pde.register_moment({1, 1});
    auto id4 = pde.register_moment({3, 1});
    tassert(pde.moments(gid2).size() == 3);
    tassert(id3 == id1);
    tassert(id2() == 2);
    tassert(id4() == 3);
    // error checking
    terror_message(pde.register_moment(0),
                   "mismatch between the velocity dimensions for the domain");
    terror_message(pde.register_moment({0, 0, 0}),
                   "mismatch between the velocity dimensions for the domain");
  }

  auto mom  = [](TestType, vector2d<TestType> const &, std::vector<TestType> &) -> void {};
  auto momf = [](TestType, vector2d<TestType> const &, momentset<TestType> const &,
                 std::vector<TestType> &) -> void {};

  {
    current_test<TestType> name_("pde moment-sources");
    prog_opts opts = make_opts("-l 2 -d 1");
    pde_domain<TestType> domain(position_dims{0}, velocity_dims{2});
    pde_scheme<TestType> pde(opts, domain);
    auto id0 = pde.register_moment({0, 2});
    auto id1 = pde.register_moment({1, 0});
    pde.set_source(momf, {id0, id1});
    terror_message(pde.set_source(mom),
                   "cannot simultaneously set a moment and non-moment source");
    pde.new_term_group();
    terror_message(pde.set_source(mom),
                   "cannot simultaneously set a moment and non-moment source");
    pde.new_term_group();
    pde.set_source(mom);
    terror_message(pde.set_source(momf, {id0, id1}),
                   "cannot simultaneously set a moment and non-moment source");
  }
}

template<typename P>
void test_discretization_manager() {
  {
    current_test<P> name_("discretization test");
    static_assert(std::is_copy_constructible_v<pde_scheme<P>>);
    static_assert(std::is_move_constructible_v<pde_scheme<P>>);
    static_assert(std::is_copy_assignable_v<pde_scheme<P>>);
    static_assert(std::is_move_assignable_v<pde_scheme<P>>);
    static_assert(std::is_copy_constructible_v<term_1d<P>>);
    static_assert(std::is_move_constructible_v<term_1d<P>>);
    static_assert(std::is_copy_assignable_v<term_1d<P>>);
    static_assert(std::is_move_assignable_v<term_1d<P>>);
    static_assert(std::is_copy_constructible_v<term_md<P>>);
    static_assert(std::is_move_constructible_v<term_md<P>>);
    static_assert(std::is_copy_assignable_v<term_md<P>>);
    static_assert(std::is_move_assignable_v<term_md<P>>);
  }
}

template<typename P>
void pde_tests() {
  test_separable_func<P>();
  test_bookkeeping<P>();
  test_pde_class<P>();
  test_discretization_manager<P>();
}

void pde_functions() {
  sfixed_func1d<double> dfx = vectorize<double>([](double x)->double { return std::sin(x); });
  sfixed_func1d<float> ffx = vectorize<float>([](float x)->float { return std::sin(x); });

  svector_func1d<double> dfxt = vectorize_t<double>([](double x)->double { return std::sin(x); });
  svector_func1d<float> ffxt = vectorize_t<float>([](float x)->float { return std::sin(x); });

  svector_func1d<double> dfxtt = vectorize_t<double>([](double x, double t)->double { return t * std::sin(x); });
  svector_func1d<float> ffxtt = vectorize_t<float>([](float x, double t)->float { return t * std::sin(x); });
}

int main(int argc, char **argv) {

  libasgard_runtime running_(argc, argv);

  all_tests global_("asgard-pde-tests", " setting up the pde");

  #ifdef ASGARD_ENABLE_DOUBLE
  pde_tests<double>();
  #endif

  #ifdef ASGARD_ENABLE_FLOAT
  pde_tests<float>();
  #endif

  pde_functions();

  return 0;
}

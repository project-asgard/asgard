#pragma once

#include "asgard_domain.hpp"

/*!
 * \defgroup asgard_pde_definition ASGarD PDE Definition
 *
 * Tools for defining a PDE description and discretization scheme.
 */

namespace asgard
{
/*!
 * \ingroup asgard_pde_definition
 * \brief Indicates special dependence in the terms
 *
 * Used to do coupling with moments.
 */
enum class term_dependence
{
  //! no coupling, just a regular term
  none,
  //! dependence on the electric field with a coefficient
  electric_field,
  //! dependence on the electric field only, coefficient is 1
  electric_field_only,
  //! moment divided by moment 0
  moment_divided_by_density,
  //! Lenard-Bernstein theta term
  lenard_bernstein_coll_theta
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Adjust the edge flux for the operator matrices
 *
 * The direction of the flux at the cell edges is determined by the sign
 * of the operator coefficient, for separable terms that is the product
 * of the one-dimensional coefficients.
 *
 * The default upwind flux will yield highest convergence rate, but it will take
 * into account only the coefficient from this dimension, i.e., assuming
 * the other dimensions have positive coefficients.
 * If a term in another dimension has a negative sign, then the upwind has
 * to manually swapped with a downwind flux.
 * If the coefficient is unknown or indeterminate, e.g., depends on the moments,
 * or the coefficient in another dimension can change sign,
 * then the central flux should be used.
 *
 * Here are some examples, where the coefficients can always be variable,
 * so long as the sign remain positive or negative or oscillates pos-neg.
 * In the example, dim 1 is always the dimension with the flux.
 *
 * <table>
 *  <tr><th> dim 1 </th><th> dim 2 </th><th> dim 3 </th><th> flux type </th></tr>
 *  <tr><th> pos-neg </th><th> positive </th><th> N/A </th><th> upwind </th></tr>
 *  <tr><th> pos-neg </th><th> negative </th><th> N/A </th><th> downwind </th></tr>
 *  <tr><th> pos-neg </th><th> negative </th><th> negative </th><th> upwind </th></tr>
 *  <tr><th> negative </th><th> positive </th><th> N/A </th><th> upwind </th></tr>
 *  <tr><th> negative </th><th> positive </th><th> negative </th><th> downwind </th></tr>
 *  <tr><th> positive </th><th> pos-neg </th><th> N/A </th><th> central </th></tr>
 * </table>
 *
 */
enum class flux_type
{
  //! default flux
  upwind   = 1,
  //! other dimensions have variable positive/negative coefficients
  central  = 0,
  //! other dimensions yield negative coefficient
  downwind = -1,
  //! (experimental) div/grad term but without the edge fluxes, used for adding artificial viscosity
  none
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Indicates wither we need to recompute matrices based different conditions
 *
 * If a term has a fix coefficient, then there will not reason to update the matrices.
 * On the other end of the spectrum, terms that depend on the PDE solution, e.g.,
 * the moments or the electric field, have to be recomputed on every stage of
 * a time advance algorithm.
 * The penalty terms have to be updated when the mesh discretization level changes.
 *
 * Currently, terms with explicit time-dependence are not supported, moment dependence
 * is supported and time-dependence is supported for sources and boundary conditions.
 */
enum class changes_with
{
  //! no need to update the operator matrices
  none,
  //! assume we must always update on change in the time or the solution field
  time
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Defines the boundary conditions for separable operator
 *
 * The separable operators are always defined on a 1d interval. Periodic conditions
 * "connect" the flux on the left-most and right-most cells, so that information
 * moving out through the boundary is added to the other side.
 * The flux can be "fixed" or "pinned" at either the left, right or bothsides,
 * defaulting to zero (homogeneous) boundary condition, but a non-zero
 * (inhomogeneous) flux can also be specified, e.g., see asgard::left_boundary_flux
 * and asgard::right_boundary_flux.
 * Finally, the flux can be unspecified, which allows the for the internal
 * dynamics of the PDE to define the actual value, e.g., an outflow condition.
 */
enum class boundary_type
{
  //! periodic boundary conditions
  periodic,
  //! fixed flux on the left end of the boundary
  left,
  //! fixed flux on the right end of the boundary
  right,
  //! fixed flux at both ends of the boundary
  bothsides,
  //! do not fix the flux on either end of the domain
  none
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Defines the type of one-dimensional operation
 */
enum class operation_type
{
  //! identity term
  identity,
  //! volume term, i.e., no derivative or boundary flux
  volume,
  //! grad term, derivative on the basis function
  grad,
  //! div term, derivative on the test function
  div,
  //! penalty term, regularizer used for stability purposes
  penalty,
  //! Robin boundary conditions, derivative depends on the values of the field
  robin,
  //! chain term, product of two or more one dimensional terms
  chain
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for an identity term
 */
struct term_identity {};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for a volume term, no boundary or flux types
 */
template<typename P = default_precision>
struct term_volume {
  //! make a volume term with constant coefficient
  explicit term_volume(no_deduce<P> cc) : coeff_(cc) {}
  //! make a volume term with given right hand side coefficient
  explicit term_volume(sfixed_func1d<P> rhs) : coeff_(std::move(rhs)) {}

  //! coefficient, constant or variable
  std::variant<P, sfixed_func1d<P>> coeff_;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for a grad term, includes flux and boundary conditions
 */
template<typename P = default_precision>
struct term_grad {
  //! make a grad term with given constant coefficient, upwind flux, and given boundary_type
  explicit term_grad(no_deduce<P> cc, boundary_type bnd = boundary_type::none)
    : coeff_(cc), boundary(bnd)
  {}
  //! make a grad term with given constant coefficient, flux_type and boundary_type
  term_grad(no_deduce<P> cc, flux_type flx, boundary_type bnd = boundary_type::none)
    : coeff_(cc), flux(flx), boundary(bnd)
  {}
  //! make a grad term with given constant coefficient, boundary_type and flux_type
  term_grad(no_deduce<P> cc, boundary_type bnd, flux_type flx)
    : coeff_(cc), flux(flx), boundary(bnd)
  {}
  //! make a grad term with given coefficient, upwind flux, and given boundary_type
  explicit term_grad(sfixed_func1d<P> cc, boundary_type bnd = boundary_type::none)
    : coeff_(std::move(cc)), boundary(bnd)
  {}
  //! make a grad term with given coefficient, flux_type and boundary_type
  term_grad(sfixed_func1d<P> cc, flux_type flx, boundary_type bnd = boundary_type::none)
    : coeff_(std::move(cc)), flux(flx), boundary(bnd)
  {}
  //! make a grad term with given coefficient, boundary_type and flux_type
  term_grad(sfixed_func1d<P> cc, boundary_type bnd, flux_type flx)
    : coeff_(std::move(cc)), flux(flx), boundary(bnd)
  {}

  //! coefficient, constant or variable
  std::variant<P, sfixed_func1d<P>> coeff_;

  //! flux type
  flux_type flux = flux_type::upwind;
  //! boundary type
  boundary_type boundary = boundary_type::none;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for a div term, includes flux and boundary conditions
 */
template<typename P = default_precision>
struct term_div {
  //! make a div term with given constant coefficient, upwind flux, and given boundary_type
  explicit term_div(no_deduce<P> cc, boundary_type bnd = boundary_type::none)
    : coeff_(cc), boundary(bnd)
  {}
  //! make a div term with given constant coefficient, flux_type and boundary_type
  term_div(no_deduce<P> cc, flux_type flx, boundary_type bnd = boundary_type::none)
    : coeff_(cc), flux(flx), boundary(bnd)
  {}
  //! make a div term with given constant coefficient, boundary_type and flux_type
  term_div(no_deduce<P> cc, boundary_type bnd, flux_type flx)
    : coeff_(cc), flux(flx), boundary(bnd)
  {}
  //! make a div term with given coefficient, upwind flux, and given boundary_type
  explicit term_div(sfixed_func1d<P> cc, boundary_type bnd = boundary_type::none)
    : coeff_(std::move(cc)), boundary(bnd)
  {}
  //! make a div term with given coefficient, flux_type and boundary_type
  term_div(sfixed_func1d<P> cc, flux_type flx, boundary_type bnd = boundary_type::none)
    : coeff_(std::move(cc)), flux(flx), boundary(bnd)
  {}
  //! make a div term with given coefficient, boundary_type and flux_type
  term_div(sfixed_func1d<P> cc, boundary_type bnd, flux_type flx)
    : coeff_(std::move(cc)), flux(flx), boundary(bnd)
  {}

  //! coefficient, constant or variable
  std::variant<P, sfixed_func1d<P>> coeff_;

  //! flux type
  flux_type flux = flux_type::upwind;
  //! boundary type
  boundary_type boundary = boundary_type::none;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for a penalty term, includes flux and boundary conditions
 */
template<typename P = default_precision>
struct term_penalty {
  //! make a penalty term with upwind flux and given boundary type
  explicit term_penalty(no_deduce<P> cc, boundary_type bnd = boundary_type::none)
    : const_coeff(cc), boundary(bnd)
  {}
  //! make a penalty term with given flux_type and boundary_type
  term_penalty(no_deduce<P> cc, flux_type flx, boundary_type bnd = boundary_type::none)
    : const_coeff(cc), flux(flx), boundary(bnd)
  {}
  //! make a penalty term with given the boundary_type and flux_type
  term_penalty(no_deduce<P> cc, boundary_type bnd, flux_type flx)
    : const_coeff(cc), flux(flx), boundary(bnd)
  {}

  //! coefficient
  P const_coeff = 1;

  //! flux type
  flux_type flux = flux_type::upwind;
  //! boundary type
  boundary_type boundary = boundary_type::none;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for a Robin term, provides left/right values
 *
 * The condition ties the value of the derivative and the field and thus it
 * acts similar to another term, as opposed to a source.
 * Robin boundary condition can be associated with second order PDEs and make
 * sense to be used only in conjunction with a div-grad chain, e.g., as in the
 * diffusion or elliptic examples.
 * The term_md associated with the Robin boundary condition should have the
 * same form as the div-grad, but with the robin term in place of the div-grad.
 */
struct term_robin {
  //! make a penalty term with upwind flux and given boundary type
  term_robin(double left, double right)
    : left_const{left}, right_const{right}
  {}

  //! left coefficient
  double left_const = 0;
  //! right coefficient
  double right_const = 0;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for chain of one-dimensional terms
 *
 * Example usage:
 * \code
 *   // declare a chain term
 *   term_1d t1d(term_chain{});
 *
 *   // add the 1d terms later
 *   t1d += term_div{-2, flux_type::upwind, boundary_type::none};
 *   t1d += term_grad{2, flux_type::upwind, boundary_type::bothsides};
 * \endcode
 */
struct term_chain {};

/*!
 * \ingroup asgard_pde_definition
 * \brief Volume term that depends on the electric field
 */
template<typename P = default_precision>
struct volume_electric {
  //! mass based only on the electric field, same as rhs being the identity function y = x
  volume_electric() {}
  //! right side depends only on the field
  explicit volume_electric(sfixed_func1d<P> rhs) : right(std::move(rhs)) {}
  //! right side depends on the field and position
  explicit volume_electric(sfixed_func1d_f<P> rhs_f) : right(std::move(rhs_f)) {}

  //! right-hand-side function, field only no spatial dependence
  std::variant<std::monostate, sfixed_func1d<P>, sfixed_func1d_f<P>> right;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Volume term that depends on a given moment divided by the density (moment 0)
 */
struct term_moment_over_density {
  //! constructor, sets the moment and the constant scale factor
  explicit term_moment_over_density(double cscale, moment mom_in)
      : scale(cscale), mom(mom_in) {}
  //! constant scale factor
  double scale;
  //! the moment to be used, must use something other than 0
  moment mom;
};
/*!
 * \ingroup asgard_pde_definition
 * \brief Volume term, the theta component of the Lenard-Bernstein collision operator 1xMv
 */
struct term_lenard_bernstein_coll_theta {
  //! constructor, sets the collision frequency for the theta term
  explicit term_lenard_bernstein_coll_theta(double collision_frequency_coefficient)
      : coeff(collision_frequency_coefficient) {}
  //! the constant coefficient to be loaded in the term_1d
  double coeff;
};

// forward declaration so it can be set as a friend
template<typename P>
class pde_scheme;
// forward declaration so it can be set as a friend
template<typename P>
struct term_manager;
// forward declaration so it can be set as a friend
template<typename P>
class discretization_manager;

/*!
 * \ingroup asgard_pde_definition
 * \brief One dimensional term, building block of separable operators
 *
 * \par Main usage
 * This class has two main modes of operation, first is as a single term representing
 * mass, div, grad, or penalty operation. The simple operations are best created
 * using the helper structs term_identity, term_mass, term_div and term_grad.
 *
 * \par
 * The second mode is to represent a chain of simple terms.
 * The operators in the chain will be multiplied together using small-matrix
 * logic in a local cell-by-cell algorithm.
 * Chains of partial terms are computationally more efficient than chains
 * of multidimensional terms, but have more restrictions on the types
 * of terms that can be chained:
 * - div or grad partial term with central flux can only chain with a mass term
 * - div or grad partial term with upwind/downwind flux can only chain with
 *   grad or div with opposing downwind/upwind flux
 * - a penalty term is equivalent to div/grad with central flux
 *
 * \par
 * Chain-of-chains is not allowed as it is unnecessary.
 *
 * \par Type-safety
 * ASGarD classes are templated to use either double or float precision, which can
 * create inconveniences with the C++ type system.
 * Consider the following code that creates a 1d mass term with coefficient 3.
 * \code
 *   // type explicitly set to float
 *   term_mass<float> fmass{3};
 *   // type explicitly set to double
 *   term_mass<double> dmass{3};
 *   // if double is available, type is double, else use float
 *   term_mass<asgard::default_precision> long_name_mass{3};
 *   // same as above but with less typing
 *   term_mass amass{3};
 * \endcode
 * In all cases the coefficient is set from a constant with type int and converted
 * to either float or double. Now take one more step and add the term to a 1D pde.
 * \code
 *   // assuming both double and float are available
 *   // the domain is 1d and the options are not important here
 *   asgard::PDEv2<float> fpde(options, domain1d);
 *
 *   // add mass term, type matches but uses lots of typing
 *   fpde += term_mass<float>{3};
 *
 *   // different types, there will be a conversion but that's fine
 *   // since ASGarD defaults to the higher precision, there may be an additional
 *   // (cheap) conversion of a single constant but no loss of precision
 *   fpde += term_mass{3};
 * \endcode
 * While this works fine for constants, it cannot be done if the coefficient is replaced
 * by a function, since there is no automatic conversion between std::vector<double>
 * and std::vector<float> and automatically doing such conversion is meaninglessly
 * expensive.
 * \code
 *   sfixed_func1d<float> rhs =
 *      [](std::vector<float> const &x, std::vector<float> &y)-> void {...};
 *
 *   // here mass will have type term_mass<float>
 *   auto mass = term_mass{rhs};
 *
 *   // using PDE of matching type
 *   PDEv2<float> fpde(options, domain1d);
 *
 *   fpde += term_1d{mass}; // OK, no need to explicitly specify 'float'
 *
 *   // creating PDE with default double precision
 *   PDEv2 pde(options, domain1d);
 *
 *   // rhs will not be converted to using std::vector<double>
 *   // a wrapper can be written but this has to be done explicitly
 *   // pde += term_1d<float> mass; // will fail to compile
 *   pde += term_1d{mass}; // will compile but yield runtime_error
 * \endcode
 * When using constant coefficients, ASGarD will handle most type conversion automatically
 * and when using variable coefficients the type does not need to be explicitly carried
 * for each template, which is convenient.
 * However, as a trade-off, when using variable coefficients and incorrect types sometimes
 * the error will occur at runtime, as opposed to compile time, since using constant vs.
 * variable coefficient is not known until runtime.
 */
template<typename P = default_precision>
class term_1d
{
public:
  //! make an identity term
  term_1d() : rhs_(P{1}) {}
  //! make an identity term
  term_1d(term_identity) : rhs_(P{1}) {}

  //! make a volume term
  term_1d(term_volume<P> mt)
    : term_1d(operation_type::volume, flux_type::central, boundary_type::none, std::move(mt.coeff_))
  {}
  //! make a volume term, hack around creating term_1d<float> from term_volume<double>
  template<typename otherP>
  term_1d(term_volume<otherP> mt)
    : term_1d(operation_type::volume, flux_type::central, boundary_type::none, std::move(mt.coeff_))
  {}
  //! make a grad term
  term_1d(term_grad<P> grd)
    : term_1d(operation_type::grad, grd.flux, grd.boundary, std::move(grd.coeff_))
  {}
  //! make a grad term
  template<typename otherP>
  term_1d(term_grad<otherP> grd)
    : term_1d(operation_type::grad, grd.flux, grd.boundary, std::move(grd.coeff_))
  {}
  //! make a div term
  term_1d(term_div<P> divt)
    : term_1d(operation_type::div, divt.flux, divt.boundary, std::move(divt.coeff_))
  {}
  //! make a div term
  template<typename otherP>
  term_1d(term_div<otherP> divt)
    : term_1d(operation_type::div, divt.flux, divt.boundary, std::move(divt.coeff_))
  {}
  //! make a penalty term
  term_1d(term_penalty<P> pent)
    : term_1d(operation_type::penalty, pent.flux, pent.boundary, nullptr, pent.const_coeff)
  {}
  //! make a penalty term
  template<typename otherP>
  term_1d(term_penalty<otherP> pent)
    : term_1d(operation_type::penalty, pent.flux, pent.boundary,
              nullptr, static_cast<P>(pent.const_coeff))
  {}
  //! make a Robin term
  term_1d(term_robin robin)
    : optype_(operation_type::robin),
      rhs_{robin_coefficients{static_cast<P>(robin.left_const),
                              static_cast<P>(robin.right_const)}}
  {}
  //! make a chain term
  term_1d(std::vector<term_1d<P>> tvec)
    : optype_(operation_type::chain), extra_(std::move(tvec))
  {
    // remove the identity terms in the chain
    int numid = 0;
    std::vector<term_1d<P>> &chain_ = std::get<std::vector<term_1d<P>>>(extra_);
    for (auto const &c : chain_) {
      if (c.is_identity())
        numid += 1;
      if (c.is_chain())
        throw std::runtime_error("cannot create a chain-of-chains of term1d");
    }

    int const numch = this->num_chain();
    if (numch == numid) {
      // all identities, nothing to chain
      optype_ = operation_type::identity;
      extra_ = std::monostate{};
    } else if (numch - numid == 1) {
      // chain has only one non-identity term
      term_1d<P> temp = [&]() -> auto {
        for (auto &c : chain_) {
          if (not c.is_identity()) {
            return std::move(c);
          }
        }
        return term_1d<P>{}; // unreachable, already checked there is 1 non-identity term
      }();
      extra_ = std::monostate{};
      *this = std::move(temp);
    } else if (numid > 0) {
      std::vector<term_1d<P>> vec = std::move(chain_);
      chain_ = std::vector<term_1d<P>>();
      chain_.reserve(vec.size() - numid);
      for (auto &c : vec) {
        if (not c.is_identity())
          chain_.emplace_back(std::move(c));
      }
    }

    check_chain();
  }
  //! make a chain term, add terms later with add_term() or +=
  term_1d(term_chain) : optype_(operation_type::chain) {}
  //! make a term that depends on the electric field
  term_1d(volume_electric<P> elmass)
    : optype_(operation_type::volume), change_(changes_with::time)
  {
    if (std::holds_alternative<sfixed_func1d<P>>(elmass.right))
      rhs_ = std::move(std::get<sfixed_func1d<P>>(elmass.right));
    else if (std::holds_alternative<sfixed_func1d<P>>(elmass.right))
      rhs_ = std::move(std::get<sfixed_func1d_f<P>>(elmass.right));

    bool const uses_field = std::holds_alternative<sfixed_func1d_f<P>>(rhs_);
    depends_ = (uses_field) ? term_dependence::electric_field
                            : term_dependence::electric_field_only;
  }
  //! make moment over density, moment dependence term
  term_1d(term_moment_over_density mover)
    : optype_(operation_type::volume),
      depends_(term_dependence::moment_divided_by_density),
      change_(changes_with::time), rhs_(static_cast<P>(mover.scale)),
      extra_(mover.mom)
  {}
  //! make a special term using the collision theta term
  term_1d(term_lenard_bernstein_coll_theta lbt)
    : optype_(operation_type::volume),
      depends_(term_dependence::lenard_bernstein_coll_theta),
      change_(changes_with::time), rhs_(static_cast<P>(lbt.coeff))
  {}

  //! reset the term back to identity
  term_1d &operator = (term_identity) {
    // without this, gcc gives strange warning about uninitialized std::function inside std::variant
    optype_   = operation_type::identity;
    depends_  = term_dependence::none;
    flux_     = flux_type::central;
    boundary_ = boundary_type::none;
    change_   = changes_with::none;
    rhs_      = P{1};
    penalty_  = 0;
    extra_ = std::monostate{};
    return *this;
  }

  //! indicates whether this is an identity term
  bool is_identity() const { return (optype_ == operation_type::identity); }
  //! indicates whether this is a mass term
  bool is_volume() const { return (optype_ == operation_type::volume); }
  //! indicates whether this is a grad term
  bool is_grad() const { return (optype_ == operation_type::grad); }
  //! indicates whether this is a div term
  bool is_div() const { return (optype_ == operation_type::div); }
  //! indicates whether this is a penalty term
  bool is_penalty() const { return (optype_ == operation_type::penalty); }
  //! indicates whether this is a Robin term
  bool is_robin() const { return (optype_ == operation_type::robin); }
  //! indicates whether this is a chain term
  bool is_chain() const { return (optype_ == operation_type::chain); }
  //! returns the operation type
  operation_type optype() const { return optype_; }
  //! returns the boundary type
  boundary_type boundary() const { return boundary_; }
  //! returns the flux type
  flux_type flux() const { return flux_; }

  //! return true if the rhs coefficient is a constant
  bool has_rhs_const() const { return std::holds_alternative<P>(rhs_); }
  //! returns true if rhs function with no field has been set
  bool has_rhs_nof() const { return std::holds_alternative<sfixed_func1d<P>>(rhs_); }
  //! returns true if rhs function with field has been set
  bool has_rhs_f() const { return std::holds_alternative<sfixed_func1d_f<P>>(rhs_); }
  //! returns true if the term has robin boundary condition set (robin or chain term1d)
  bool has_robin() const { return std::holds_alternative<robin_coefficients>(rhs_); }
  //! return the rhs function, no file dependence
  sfixed_func1d<P> const &get_rhs() const { return std::get<sfixed_func1d<P>>(rhs_); }
  //! calls the right-hand-side function
  void rhs(std::vector<P> const &x, std::vector<P> &fx) const {
    std::get<sfixed_func1d<P>>(rhs_)(x, fx);
  }

  //! get the moment that is in the denominator, only for moment over density case
  moment const &moment_over() const { return std::get<moment>(extra_); }

  //! returns true if the term has a vector of moments
  bool has_moment_ids() const { return std::holds_alternative<std::vector<moment_id>>(extra_); }
  //! get the ids of all moments needed by this 1d term
  std::vector<moment_id> const &moment_ids() const { return std::get<std::vector<moment_id>>(extra_); }

  //! calls the rhs function that depends on the field
  void field(std::vector<P> const &x, std::vector<P> const &f, std::vector<P> &fx) const {
    std::get<sfixed_func1d_f<P>>(x, f, fx);
  }

  //! returns the constant right-hand-side
  P rhs_const() const { return std::get<P>(rhs_); }

  //! can read the change option
  changes_with change() const { return change_; }

  //! returns the extra dependence
  term_dependence depends() const { return depends_; }

  //! (chain-mode only) number of chained terms
  int num_chain() const { return static_cast<int>(std::get<std::vector<term_1d<P>>>(extra_).size()); }
  //! (chain-mode only) get the i-th term in the chain
  term_1d<P> const &operator[](int i) const { return chain_link(i); }
  //! (chain-mode only) get the last entry in the chain
  term_1d<P> const &chain_back() const { return std::get<std::vector<term_1d<P>>>(extra_).back(); };
  //! (chain-mode only) get the i-th term in the chain
  term_1d<P> const &chain_link(int i) const { return std::get<std::vector<term_1d<P>>>(extra_)[i]; }
  //! (chain-mode only) get the i-th term in the chain
  term_1d<P> &chain_link(int i) { return std::get<std::vector<term_1d<P>>>(extra_)[i]; }
  //! (chain-mode only) add one more term to the chain
  void add_term(term_1d<P> tm) {
    std::get<std::vector<term_1d<P>>>(extra_).emplace_back(std::move(tm));
    check_chain();
  }
  //! (chain-mode only) add one more term to the chain
  term_1d<P> & operator += (term_1d<P> tm) {
    this->add_term(std::move(tm));
    return *this;
  }
  //! returns true if the term has a flux
  bool has_flux() const {
    if (optype_ == operation_type::chain) {
      for (auto const &cc : std::get<std::vector<term_1d<P>>>(extra_))
        if (not cc.is_identity() and not cc.is_volume())
          return true;
      return false;
    } else {
      return (not this->is_identity() and not this->is_volume());
    }
  }
  //! add penalty to a div or grad term, more efficient than adding additional term
  void set_penalty(P penalty_coefficient) {
    rassert(optype_ == operation_type::div or optype_ == operation_type::grad
            or optype_ == operation_type::chain,
            "penalty can be added only to div grad or chain terms, if added to a chain, "
            "the flux and boundary condition will be taken from the back of the chain");
    rassert(penalty_coefficient > 0, "penalty coefficient has to be positive");
    penalty_ = penalty_coefficient;
  }
  //! get the current penalty coefficient
  P penalty() const { return penalty_; }
  //! returns true if the associated matrix is diagonal
  bool is_diagonal() const {
    return (optype_ != operation_type::div and optype_ != operation_type::grad
            and optype_ != operation_type::penalty);
  }
  //! returns true if the associated matrix is tri-diagonal
  bool is_tri_diag() const {
    return (optype_ == operation_type::div or optype_ == operation_type::grad
            or optype_ == operation_type::penalty);
  }
  //! left Robin condition
  P left_robin() const { return std::get<robin_coefficients>(rhs_).left; }
  //! right Robin condition
  P right_robin() const { return std::get<robin_coefficients>(rhs_).right; }

  //! add a robin boundary condition to a chain term, more efficient than adding additional terms
  void set_left_robin(P left) {
    rassert(is_robin() or is_chain(), "robin boundary conditions can be set only for robin and chain terms");
    rassert(std::holds_alternative<robin_coefficients>(rhs_) or std::holds_alternative<std::monostate>(rhs_),
            "setting robin conditions but the coefficient has already beens set for another term type");
    if (std::holds_alternative<std::monostate>(rhs_))
      rhs_ = robin_coefficients{};
    std::get<robin_coefficients>(rhs_).left = left;
  }
  //! add a robin boundary condition to a chain term, more efficient than adding additional terms
  void set_right_robin(P right) {
    rassert(is_robin() or is_chain(), "robin boundary conditions can be set only for robin and chain terms");
    rassert(std::holds_alternative<robin_coefficients>(rhs_) or std::holds_alternative<std::monostate>(rhs_),
            "setting robin conditions but the coefficient has already beens set for another term type");
    if (std::holds_alternative<std::monostate>(rhs_))
      rhs_ = robin_coefficients{};
    std::get<robin_coefficients>(rhs_).right = right;
  }

  // both the pde_scheme and term_manager need access to the internal data
  // to manage the internals of the term_1d
  friend class pde_scheme<P>;
  friend struct term_manager<P>;

private:
  void flip_flux() {
    // for construction purposes, flip the upwind/downwing flux for the grad term
    if (optype_ == operation_type::grad) {
      if (flux_ == flux_type::upwind)
        flux_ = flux_type::downwind;
      else if (flux_ == flux_type::downwind)
        flux_ = flux_type::upwind;
    }
  }
  //! helper constructor
  term_1d(operation_type opt, flux_type flx, boundary_type bnd, sfixed_func1d<P> frhs, P crhs)
      : optype_(opt), flux_(flx), boundary_(bnd)
  {
    assert(optype_ != operation_type::identity);
    if (frhs)
      rhs_ = std::move(frhs);
    else
      rhs_ = crhs;

    flip_flux();
  }
  //! helper constructor
  term_1d(operation_type opt, flux_type flx, boundary_type bnd,
          std::variant<P, sfixed_func1d<P>> coeff)
      : optype_(opt), flux_(flx), boundary_(bnd)
  {
    assert(optype_ != operation_type::identity);
    if (std::holds_alternative<P>(coeff))
      rhs_ = std::get<P>(coeff);
    else
      rhs_ = std::move(std::get<sfixed_func1d<P>>(coeff));

    flip_flux();
  }
  //! helper constructor
  template<typename OtherP>
  term_1d(operation_type opt, flux_type flx, boundary_type bnd,
          std::variant<OtherP, sfixed_func1d<OtherP>> coeff)
      : optype_(opt), flux_(flx), boundary_(bnd)
  {
    assert(optype_ != operation_type::identity);
    rassert(std::holds_alternative<OtherP>(coeff),
            "cannot construct term1d with incompatible precision and non-constant coefficient");
    rhs_ = static_cast<P>(std::get<OtherP>(coeff));

    flip_flux();
  }

  //! (chain-mode only) access the i-th term in the chain, allows mods
  term_1d<P> &chain(int i) { return std::get<std::vector<term_1d<P>>>(extra_)[i]; }
  //! check if the chain has wrong set of fluxes
  void check_chain() {
    if (not std::holds_alternative<std::vector<term_1d<P>>>(extra_))
      return; // not actually a chain
    int side = 0;
    int central = 0;
    std::vector<term_1d<P>> const &chain_ = std::get<std::vector<term_1d<P>>>(extra_);
    for (int i : iindexof(chain_)) {
      if (chain_[i].is_volume())
        continue;
      if (chain_[i].flux() == flux_type::central)
        central ++;
      else
        side ++;
    }
    rassert(central <= 1, "cannot chain two central fluxes together");
    rassert(not (central == 1 and side > 0),
            "cannot chain a central flux with a side flux");
    rassert(side <= 2, "cannot chain more than two non-central fluxes");
  }

  operation_type optype_ = operation_type::identity;
  term_dependence depends_ = term_dependence::none;

  flux_type flux_ = flux_type::central;
  boundary_type boundary_ = boundary_type::none;

  changes_with change_ = changes_with::none;

  // holds coefficients, either constant coefficient
  // or left/right coefficient for constant Robin conditions
  struct robin_coefficients {
    P left = 0;
    P right = 0;
  };

  std::variant<std::monostate, P, robin_coefficients,
               sfixed_func1d<P>, sfixed_func1d_f<P>> rhs_ = std::monostate{};

  P penalty_ = 0;

  // extra meta-data for the term1d, could use a moment for moment over density
  // could use a list of moments for LB or list of term_1d for a chain
  std::variant<std::monostate, moment,
               std::vector<moment_id>, std::vector<term_1d<P>>> extra_ = std::monostate{};
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Separable mass term, i.e., num-dims volume 1d terms
 *
 * A regular term_1d that is volume or a term_md with with mass terms can depend on time,
 * e.g., via moments, or can be negative in some areas of the domain.
 * The mass-md term contains only volume terms that are time-independent and have
 * an always positive coefficient.
 */
template<typename P = default_precision>
class mass_md {
public:
  //! constructs an empty term, nothing selected
  mass_md() = default;
  //! constructs an identity term
  explicit mass_md(int dims) : num_dims_(dims) {}
  //! construct a term from the given list
  mass_md(std::initializer_list<term_1d<P>> list)
      : num_dims_(static_cast<int>(list.size()))
  {
    assert(num_dims_ <= max_num_dimensions);
    for (int d : iindexof(num_dims_)) {
      rassert((list.begin() + d)->is_volume() or (list.begin() + d)->is_identity(),
              "mass_md terms must be volume or identity");
      rassert((list.begin() + d)->depends() == term_dependence::none,
              "the mass_md terms cannot depend on moments or the electric field")
      terms_[d] = std::move(*((list.begin() + d)));
    }
  }
  //! construct a term from the given list
  mass_md(std::vector<term_1d<P>> list)
      : num_dims_(static_cast<int>(list.size()))
  {
    assert(num_dims_ <= max_num_dimensions);
    for (int d : iindexof(num_dims_)) {
      rassert(list[d].is_volume() or list[d].is_identity(),
              "mass_md terms must be volume or identity");
      terms_[d] = std::move(list[d]);
    }
  }
  //! returns the number of dimensions
  int num_dims() const { return num_dims_; }

  //! indicates whether the dimension and terms have been initialized
  operator bool () const { return (num_dims_ > 0); }

  //! returns true if all terms are identity
  bool is_identity() const {
    for (int d : iindexof(num_dims_))
      if (not terms_[d].is_identity())
        return false;
    return true;
  }
  //! access the d-th term
  term_1d<P> const &operator[] (int d) const { return terms_[d]; }
  //! access the d-th term
  term_1d<P> const &dim(int d) const { return terms_[d]; }

private:
  int num_dims_ = 0;

  std::array<term_1d<P>, max_num_dimensions> terms_;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Intermediate container for a multidimensional interpolation term
 */
template<typename P>
struct term_interp {
  //! create the intermediate term and set the interpolation function
  explicit term_interp(md_func_f<P> itep)
      : interp(std::move(itep)) {}
    //! create the intermediate term and set the interpolation function
  explicit term_interp(md_gpu_func_f<P> itep)
      : interp(std::move(itep)) {}
  //! create the term with the moment interpolation function and moment ids
  explicit term_interp(md_mom_func_f<P> itep, std::vector<moment_id> ids)
      : interp(std::move(itep)), mids(std::move(ids)) {}
  //! create the term with the moment interpolation function and moment ids
  explicit term_interp(md_gpu_mom_func_f<P> itep, std::vector<moment_id> ids)
      : interp(std::move(itep)), mids(std::move(ids)) {}
  //! holds the interpolation function
  std::variant<md_func_f<P>, md_mom_func_f<P>, md_gpu_func_f<P>, md_gpu_mom_func_f<P>> interp;
  //! moment ids required for the interpolation function
  std::vector<moment_id> mids;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Helper struct to make boundary_flux and set the left flag
 *
 */
template<typename P = default_precision>
struct left_boundary_flux {
  //! make a null term, will have to be reinitialized
  left_boundary_flux() = default;
  //! set boundary condition with the given separable function
  explicit left_boundary_flux(separable_func<P> f)
    : func(std::move(f))
  {
    rassert(std::get<separable_func<P>>(func).is_valid(),
            "invalid separable function for left boundary flux");
    chain_level.fill(-1);
  }
  //! create a new term and set the chain levels
  explicit left_boundary_flux(separable_func<P> f, std::vector<int> const &clevel)
    : func(std::move(f))
  {
    rassert(std::get<separable_func<P>>(func).is_valid(),
            "invalid separable function for left boundary flux");
    rassert(clevel.size() == static_cast<size_t>(std::get<separable_func<P>>(func).num_dims()),
            "the number of specified chain levels must match dimension of "
            "the separable_func in construction of left_boundary_flux");
    chain_level.fill(-1);
    for (int d : iindexof(clevel))
      chain_level[d] = clevel[d];
  }
  //! set boundary condition with given non-separable flux
  explicit left_boundary_flux(md_func<P> f)
    : func(std::move(f))
  {
    rassert(std::get<md_func<P>>(func), "invalid non-separable function for left boundary flux");
    chain_level.fill(-1);
  }
  //! the separable function
  boundary_func<P> func;
  //! the chain levels
  std::array<int, max_num_dimensions> chain_level;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Helper struct to make boundary_flux and set the right flag
 *
 */
template<typename P = default_precision>
struct right_boundary_flux {
  //! make a null term, will have to be reinitialized
  right_boundary_flux() = default;
  //! set boundary condition with the given separable function
  explicit right_boundary_flux(separable_func<P> f)
    : func(std::move(f))
  {
    rassert(std::get<separable_func<P>>(func).is_valid(), "invalid separable function for right boundary flux");
    chain_level.fill(-1);
  }
  //! create a new term and set the chain levels
  explicit right_boundary_flux(separable_func<P> f, std::vector<int> const &clevel)
    : func(std::move(f))
  {
    rassert(std::get<separable_func<P>>(func).is_valid(), "invalid separable function for right boundary flux");
    rassert(clevel.size() == static_cast<size_t>(std::get<separable_func<P>>(func).num_dims()),
            "the number of specified chain levels must match dimension of "
            "the separable_func in construction of right_boundary_flux");
    chain_level.fill(-1);
    for (int d : iindexof(clevel))
      chain_level[d] = clevel[d];
  }
  //! set boundary condition with given non-separable flux
  explicit right_boundary_flux(md_func<P> f)
    : func(std::move(f))
  {
    rassert(std::get<md_func<P>>(func), "invalid non-separable function for right boundary flux");
    chain_level.fill(-1);
  }
  //! the separable function
  boundary_func<P> func;
  //! the chain levels
  std::array<int, max_num_dimensions> chain_level;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Helper struct to make boundary_flux and set both left and right flags
 *
 * This is useful when the boundary condition at the left and right points
 * have exactly the same value.
 * If the term is using boundary_type::bothsides but the left and right
 * values are different, then left_boundary_flux and right_boundary_flux
 * have to be specified separately.
 */
template<typename P = default_precision>
struct sym_boundary_flux {
  //! make a null term, will have to be reinitialized
  sym_boundary_flux() = default;
  //! set boundary condition with the given separable function
  explicit sym_boundary_flux(separable_func<P> f)
    : func(std::move(f))
  {
    rassert(f.is_valid(), "invalid separable function for symmetric boundary flux");
    chain_level.fill(-1);
  }
  //! create a new term and set the chain levels
  explicit sym_boundary_flux(separable_func<P> f, std::vector<int> const &clevel)
    : func(std::move(f))
  {
    rassert(f.is_valid(), "invalid separable function for symmetric boundary flux");
    rassert(clevel.size() == static_cast<size_t>(func.num_dims()),
            "the number of specified chain levels must match dimension of "
            "the separable_func in construction of sym_boundary_flux");
    chain_level.fill(-1);
    for (int d : iindexof(clevel))
      chain_level[d] = clevel[d];
  }
  //! set boundary condition with given non-separable flux
  explicit sym_boundary_flux(md_func<P> f)
    : func(std::move(f))
  {
    rassert(std::get<md_func<P>>(func), "invalid non-separable function for symmetric boundary flux");
    chain_level.fill(-1);
  }
  //! the separable function
  boundary_func<P> func;
  //! the chain levels
  std::array<int, max_num_dimensions> chain_level;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Specifies the flux at the boundary, e.g., Dirichlet boundary condition
 *
 * Construct an instance using one of the helpers.
 */
template<typename P = default_precision>
class boundary_flux {
public:
  //! makes default, zero boundary flux
  boundary_flux() { ch_level_.fill(-1); }
  //! make a left boundary flux
  boundary_flux(left_boundary_flux<P> lbf)
    : side_(left_side), func_(std::move(lbf.func)), ch_level_(lbf.chain_level)
  {}
  //! make a right boundary flux
  boundary_flux(right_boundary_flux<P> rbf)
    : side_(right_side), func_(std::move(rbf.func)), ch_level_(rbf.chain_level)
  {}
  //! make a symmetric boundary flux
  boundary_flux(sym_boundary_flux<P> sbf)
    : side_(both_sides), func_(std::move(sbf.func)), ch_level_(sbf.chain_level)
  {}

  //! true if this is left flux
  bool is_left() const { return (side_ != right_side); }
  //! true if this is right flux
  bool is_right() const { return (side_ != left_side); }

  //! check if object has been initialized
  operator bool () const { return (side_ != unset); }
  //! returns const-ref to the stored function
  separable_func<P> const &func() const { return std::get<separable_func<P>>(func_); }
  //! returns the variant storing the function
  boundary_func<P> const &var_func() const { return func_; }
  //! return the chain level for the given dimension, allows modification
  int &chain_level(int dim) { return ch_level_[dim]; }
  //! return the chain level for the given dimension
  int const &chain_level(int dim) const { return ch_level_[dim]; }

  //! true if the term contains a separable function
  bool is_separable() const {
    return std::holds_alternative<separable_func<P>>(func_);
  }

  // allow access by the term_manager
  friend struct term_manager<P>;

private:
  enum bf_mode { left_side, right_side, both_sides, unset };

  bf_mode side_ = unset;
  boundary_func<P> func_;
  std::array<int, max_num_dimensions> ch_level_;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Source to be added to the pde_scheme
 *
 * This is an optional wrapper that allows syntax of the form
 * \code
 *   pde += asgard::source<P>(asgard::separable_func<P>{....});
 * \endcode
 */
template<typename P>
struct source {
  //! make a separable source
  source(separable_func<P> s) : func_(std::move(s)) {
    rassert(std::get<separable_func<P>>(func_).is_valid(),
            "invalid separable function for source entry");
  }
  //! make an interpolation source
  source(md_func<P> s) : func_(std::move(s))
  {}
  //! make an interpolation source using a GPU device data
  source(md_gpu_func<P> s) : func_(std::move(s))
  {
    static_assert(has_gpu_enabled<source<P>>,
                  "cannot set a GPU source function without CUDA or ROCM enabled");
  }
  //! make an interpolation moment source
  source(md_mom_func<P> s, std::vector<moment_id> mids)
    : func_(std::move(s)), mids_(std::move(mids))
  {}
  //! make an interpolation moment source with indicies
  source(md_mom_idx_func<P> s, std::vector<moment_id> mids)
    : func_(std::move(s)), mids_(std::move(mids))
  {}
  //! make an interpolation moment source using a GPU device data
  source(md_gpu_mom_func<P> s, std::vector<moment_id> mids)
    : func_(std::move(s)), mids_(std::move(mids))
  {
    static_assert(has_gpu_enabled<source<P>>,
                  "cannot set a GPU moment source function without CUDA or ROCM enabled");
  }

  //! variant holding all permissible function types
  std::variant<separable_func<P>, md_func<P>, md_mom_func<P>, md_mom_idx_func<P>,
               md_gpu_func<P>, md_gpu_mom_func<P>> func_;
  //! holds the moment ids for moment sources
  std::vector<moment_id> mids_;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Multidimensional term of the partial differential equation
 *
 * The term can be one of three modes:
 * - a separable term consisting of a number of one-dimensional chains, one per dimension
 * - an interpolation term, possibly non-linear and non-separable
 * - a chain of separable or interpolation terms
 *
 * Cannot create a separable term with all pterm_chain as identity.
 * A chain can be build only of separable and interpolation terms, recursive chains
 * are not allowed.
 */
template<typename P = default_precision>
class term_md
{
public:
  //! indicates the mode of the multi-dimensional term
  enum class mode { separable, interpolatory, chain };

  //! empty term, to be reinitialized later
  term_md() = default;

  //! 1d separable case
  template<typename otherP>
  term_md(term_1d<otherP> trm)
    : term_md({std::move(trm), })
  {}
  //! multi-dimensional separable case, using initializer list
  term_md(std::initializer_list<term_1d<P>> clist)
    : mode_(mode::separable), num_dims_(static_cast<int>(clist.size()))
  {
    int num_identity = 0;
    assert(num_dims_ <= max_num_dimensions);
    interp_.template emplace<std::array<term_1d<P>, max_num_dimensions>>();
    auto &sep = get_sep();
    for (int i : iindexof(num_dims_)) {
      sep[i] = std::move(*(clist.begin() + i));
      if (sep[i].is_identity())
        num_identity++;
    }

    if (num_identity == num_dims_)
      throw std::runtime_error("cannot create term_md with all terms being identities");
  }
  //! multi-dimensional separable case, using std::vector
  term_md(std::vector<term_1d<P>> clist)
    : mode_(mode::separable), num_dims_(static_cast<int>(clist.size()))
  {
    int num_identity = 0;
    assert(num_dims_ <= max_num_dimensions);
    interp_.template emplace<std::array<term_1d<P>, max_num_dimensions>>();
    auto &sep = get_sep();
    for (int i : iindexof(num_dims_)) {
      sep[i] = std::move(*(clist.begin() + i));
      if (sep[i].is_identity())
        num_identity++;
    }

    if (num_identity == num_dims_)
      throw std::runtime_error("cannot create term_md with all terms being identities");
  }
  //! list of multi-dimensional terms, from initializer list
  term_md(std::initializer_list<term_md<P>> clist)
    : mode_(mode::chain), chain_(std::move(clist))
  {
    // first pass, look for term with set dimensions and disallow recursive chaining
    for (auto const &ch : chain_)
    {
      switch (ch.term_mode())
      {
        case mode::chain:
          throw std::runtime_error("recursive chains (chain with chains) of term_md are not supported");
          break;
        case mode::separable:
          num_dims_ = ch.num_dims();
          break;
        default: // work on interpolation later
          break;
      }
    }

    for (auto const &ch : chain_)
    {
      if (ch.term_mode() == mode::separable and ch.num_dims() != num_dims_)
        throw std::runtime_error("inconsistent dimension of terms in the chain");
    }
  }
  //! list of multi-dimensional terms, from std::vector
  term_md(std::vector<term_md<P>> clist)
    : mode_(mode::chain), chain_(std::move(clist))
  {
    // first pass, look for term with set dimensions and disallow recursive chaining
    for (auto const &ch : chain_)
    {
      switch (ch.term_mode())
      {
        case mode::chain:
          throw std::runtime_error("recursive chains (chain with chains) of term_md are not supported");
          break;
        case mode::separable:
          num_dims_ = ch.num_dims();
          break;
        default: // work on interpolation later
          break;
      }
    }

    for (auto const &ch : chain_)
    {
      if (ch.term_mode() == mode::separable and ch.num_dims() != num_dims_)
        throw std::runtime_error("inconsistent dimension of terms in the chain");
    }
  }
  //! set an interpolation term
  term_md(term_interp<P> tint)
    : mode_(mode::interpolatory), mids_(std::move(tint.mids))
  {
    if (std::holds_alternative<md_mom_func_f<P>>(tint.interp)) {
      rassert(not mids_.empty(), "moment interpolation set but no moment_id provides");
      interp_ = std::move(std::get<md_mom_func_f<P>>(tint.interp));
    } else if (std::holds_alternative<md_gpu_func_f<P>>(tint.interp)) {
      #if !defined(ASGARD_USE_CUDA) && !defined(ASGARD_USE_ROCM)
      rassert(not std::holds_alternative<md_gpu_func_f<P>>(tint.interp),
              "the GPU interpolation functions requires CUDA or ROCM enabled");
      #endif
      interp_ = std::move(std::get<md_gpu_func_f<P>>(tint.interp));
    } else if (std::holds_alternative<md_gpu_mom_func_f<P>>(tint.interp)) {
      #if !defined(ASGARD_USE_CUDA) && !defined(ASGARD_USE_ROCM)
      rassert(not std::holds_alternative<md_gpu_mom_func_f<P>>(tint.interp),
              "the GPU interpolation functions requires CUDA or ROCM enabled");
      #endif
      interp_ = std::move(std::get<md_gpu_mom_func_f<P>>(tint.interp));
    } else
      interp_ = std::move(std::get<md_func_f<P>>(tint.interp));
  }

  //! (separable mode only) get the 1d term with index i
  term_1d<P> &dim(int i) {
    assert(mode_ == mode::separable);
    return get_sep()[i];
  }
  //! (separable mode only) get the 1d term with index i, const overload
  term_1d<P> const &dim(int i) const {
    assert(mode_ == mode::separable);
    return get_sep()[i];
  }

  //! get the chain term with index i
  term_md<P> &chain(int i) {
    assert(mode_ == mode::chain);
    return chain_[i];
  }
  //! get the chain term with index i, const-overload
  term_md<P> const &chain(int i) const {
    assert(mode_ == mode::chain);
    return chain_[i];
  }

  //! returns true if the term has been set, i.e., dims is non-zero
  operator bool () const { return (num_dims_ > 0); }

  //! indicate which mode is being used
  mode term_mode() const { return mode_; }
  //! returns true if the terms is chain term
  bool is_chain() const { return (mode_ == mode::chain); }
  //! returns true if the terms is separable
  bool is_separable() const { return (mode_ == mode::separable); }
  //! return true if the term uses interpolation
  bool is_interpolatory() const { return (mode_ == mode::interpolatory); }
  //! return true if the term uses the electric field
  bool is_electric(moments_list const &moments) const {
    auto check_poisson = [](term_1d<P> const &single)
    -> bool {
      return (single.depends() == term_dependence::electric_field or
              single.depends() == term_dependence::electric_field_only);
    };
    switch(mode_) {
      case mode::chain:
        for (term_md<P> const &ch : chain_)
          if (ch.is_electric(moments)) return true;
        break;
      case mode::separable:
        for (term_1d<P> const &sep : get_sep())
          if (check_poisson(sep)) return true;
        break;
      case mode::interpolatory:
        for (moment_id const &mid : mids_)
          if (moments[mid].is_electric()) return true;
        break;
      default:
        throw std::runtime_error("Unknown term_md mode #" + std::to_string(static_cast<int>(mode_)) + " found");
    }
    return false;
  }
  //! return true if the term uses interpolation on the GPU device
  bool is_gpu_interpolatory() const {
    return std::holds_alternative<md_gpu_func_f<P>>(interp_)
           or std::holds_alternative<md_gpu_mom_func_f<P>>(interp_);
  }

  //! sets the mass term
  void set_mass(mass_md<P> tmass) {
    rassert(is_separable(), "mass can only be set for a separable term");
    rassert(tmass.num_dims() == num_dims_, "the mass for term_md must have matching dimensions");
    mass_ = std::move(tmass);
  }
  //! returns the stored mass term
  mass_md<P> const &mass() const { return mass_; }

  //! separable case only, the number of dimensions
  int num_dims() const { return num_dims_; }
  //! (internal use) interpolation or chain mode only, set the number of dimensions
  void set_num_dimensions(int dims) {
    if (num_dims_ == dims)
      return;

    switch (mode_) {
      case mode::separable:
        throw std::runtime_error("wrong number of dimensions of separable term");
      case mode::interpolatory:
        num_dims_ = dims;
        break;
      default: // case mode::chain:
        num_dims_ = dims;
        for (auto &ch : chain_)
        {
          if (ch.term_mode() == mode::separable and ch.num_dims() != num_dims_)
            throw std::runtime_error("wrong number of dimensions of separable term in a chain");
          ch.set_num_dimensions(num_dims_);
        }
        break;
    }
  }
  //! chain case only, the number of chained terms
  int num_chain() const { return static_cast<int>(chain_.size()); }
  //! returns the dimension with flux, only one such is allowed, returns -1 if no flux is used
  int flux_dim() const {
    if (is_chain()) {
      int dir  = -1;
      size_t c = 0;
      while (dir == -1 and c < chain_.size())
        dir = chain_[c++].flux_dim();
      return dir;
    } else if (is_separable()) {
      auto const &sep = get_sep();
      for (int d : iindexof(num_dims_)) {
        if (sep[d].has_flux())
          return d;
      }
    }
    return -1;
  }
  //! add new inhomogeneous boundary function to the term
  term_md<P> operator += (boundary_flux<P> bf) {
    rassert(is_separable(), "cannot add separable boundary conditions to non-separable term_md");
    int fd = flux_dim();
    rassert(fd != -1,
            "cannot set boundary conditions for term_md with no derivatives");
    if (bf.is_separable()) {
      rassert(bf.func().num_dims() == num_dims_,
              "wrong dimension set for boundary flux given to term_md");
      rassert(bf.func().is_const(dimension_id{fd}),
              "the flux function has to be constant in the dimension of term_md::flux_dim()")
    }
    bc_flux_.emplace_back(std::move(bf));
    return *this;
  }
  //! applies the interpolation function, vals = f(t, x, f)
  void interp(P t, vector2d<P> const &x, std::vector<P> const &f, std::vector<P> &vals) const {
    assert(std::holds_alternative<md_func_f<P>>(interp_));
    std::get<md_func_f<P>>(interp_)(t, x, f, vals);
  }
  //! returns true if the term uses moment interpolation
  bool is_interp_mom() const { return std::holds_alternative<md_mom_func_f<P>>(interp_); }
  //! applies the moment interpolation function, vals = f(t, x, m, f)
  void interp(P t, vector2d<P> const &x, momentset<P> const &moments,
              std::vector<P> const &f, std::vector<P> &vals) const {
    assert(std::holds_alternative<md_mom_func_f<P>>(interp_));
    std::get<md_mom_func_f<P>>(interp_)(t, x, moments, f, vals);
  }
  //! get the moment ids for interpolation
  std::vector<moment_id> const &get_interp_moments() const { return mids_; }
  //! get the boundary fluxes
  std::vector<boundary_flux<P>> const &get_bc_flux() const { return bc_flux_; }
  //! returns true if the boundary condition returns interpolation flux
  bool has_interp_bc() const {
    for (auto const &b : bc_flux_)
      if (not b.is_separable())
        return true;
    return false;
  }

  //! applies the function on the GPU device, vals = f(n, t, x, f)
  void interp(int64_t num_points, P t, P const x[], P const f[], P vals[]) const {
    assert(std::holds_alternative<md_gpu_func_f<P>>(interp_));
    std::get<md_gpu_func_f<P>>(interp_)(num_points, t, x, f, vals);
  }

  //! applies the function on the GPU device, vals = f(n, t, x, moments, f)
  void interp(int64_t num_points, P t, P const x[], momentset_gpu<P> const &moments,
              P const f[], P vals[]) const
  {
    assert(std::holds_alternative<md_gpu_mom_func_f<P>>(interp_));
    std::get<md_gpu_mom_func_f<P>>(interp_)(num_points, t, x, moments, f, vals);
  }

  // both the pde_scheme and term_manager need access to the internal data
  // to manage the internals of the term_md
  friend class pde_scheme<P>;
  friend struct term_manager<P>;

private:
  // get the const-array for the separable terms
  std::array<term_1d<P>, max_num_dimensions> const &
  get_sep() const { return std::get<std::array<term_1d<P>, max_num_dimensions>>(interp_); }
  // get the array for the separable terms
  std::array<term_1d<P>, max_num_dimensions> &
  get_sep() { return std::get<std::array<term_1d<P>, max_num_dimensions>>(interp_); }

  // mode for the term
  mode mode_ = mode::interpolatory;
  // separable case
  int num_dims_ = 0;
  mass_md<P> mass_;
  // non-separable/interpolation case, with or without moments
  std::variant<std::monostate,
               std::array<term_1d<P>, max_num_dimensions>,
               md_func_f<P>,
               md_mom_func_f<P>,
               md_gpu_func_f<P>,
               md_gpu_mom_func_f<P>> interp_ = std::monostate{};
  // moments needed by the interpolation
  std::vector<moment_id> mids_;
  // chain of other terms
  std::vector<term_md<P>> chain_;
  // boundary conditions
  std::vector<boundary_flux<P>> bc_flux_;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Contains shorthand notation for common operators
 *
 * Many PDEs are build from common building blocks, divergence, Laplacian, etc.
 * ASGarD has a list of commonly used operators as a shorthand when defining
 * custom PDEs.
 */
namespace operators {

/*!
 * \ingroup asgard_pde_definition
 * \brief Adds the Lenard-Bernstein collision operator to the PDE
 *
 * See \ref asgard_examples_vplb "Example: Vlasov-Poisson-Lenard-Bernstein"
 * for references that describe the operator.
 *
 * Currently sets homogeneous (zero) boundary conditions at the edge of the velocity domain.
 */
struct lenard_bernstein_collisions {
  //! sets the Lenard-Bernstein collision operator with the given collision frequency
  explicit lenard_bernstein_collisions(double coll_frequency) : nu(coll_frequency) {}
  //! collision frequency
  double nu = 0;
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Adds the simple form of Bhatnagar-Gross-Krook collisions
 *
 * See \ref asgard_examples_bgk "Example: Bhatnagar-Gross-Krook" for the definition of the operator.
 */
struct simple_bgk_collisions {
  //! sets the simple Bhatnagar-Gross-Krook collision operator with the given collision frequency
  explicit simple_bgk_collisions(double coll_frequency) : nu(coll_frequency) {}
  //! collision frequency
  double nu = 0;
};

} // namespace::operators

/*!
 * \ingroup asgard_pde_definition
 * \brief Container for group id associated with imex explicit step
 */
struct imex_explicit_group {
  //! sets the explicit group
  explicit imex_explicit_group(int g = -2) : gid(g) {}
  //! the group id
  int gid = -2;
};
/*!
 * \ingroup asgard_pde_definition
 * \brief Container for group id associated with imex implicit step
 */
 struct imex_implicit_group {
  //! sets the implicit group
  explicit imex_implicit_group(int g = -2) : gid(g) {}
  //! the group id
  int gid = -2;
};
/*!
 * \ingroup asgard_pde_definition
 * \brief Strong type for a group-id, implicit, explicit, custom, etc.
 */
struct group_id {
  //! make a generic id from an explicit group
  explicit group_id(imex_explicit_group ie) : gid(ie.gid) {}
  //! make a generic id from an implicit group
  explicit group_id(imex_implicit_group ii) : gid(ii.gid) {}
  //! sets the implicit group
  explicit constexpr group_id(int g = -1) : gid(g) {}
  //! get the group id
  constexpr int operator () () const { return gid; }
  //! compare the two group ids
  bool operator == (group_id const &other) const { return (other.gid == gid); }
  //! compare the two group ids
  bool operator != (group_id const &other) const { return not (*this == other); }
  //! check if the id is between -1 and the max bound, used for sanity checking
  bool is_valid(size_t index_end) const {
    return (-1 <= gid and gid < static_cast<int>(index_end));
  }
  //! the group id
  int gid = -1;
  //! indicates all groups
  static constexpr group_id all() { return group_id{-1}; }
};

/*!
 * \ingroup asgard_pde_definition
 * \brief Container for terms, sources, boundary conditions, etc.
 *
 * The PDE descriptor only indirectly specifies a partial differential equation,
 * the primary objective is to specify the discretization scheme.
 *
 * The main components are:
 * - asgard::pde_domain defining the dimensions and ranges for each dimension
 * - asgard::prog_opts defining user options for sparse grid, time-stepping scheme
 *   and many others
 * - initial conditions
 * - terms indicating differential and integral operators
 * - source terms that appear on the right-hand-side of the equation
 *
 * The first two are defined in the constructor of the object and the others
 * can be specified later. See the included examples.
 */
template<typename P = default_precision>
class pde_scheme
{
public:
  //! used for sanity/error checking
  using precision_mode = P;

  //! creates an empty pde
  pde_scheme() = default;
  //! initialize the pde over the domain
  pde_scheme(prog_opts opts, pde_domain<P> domain)
    : options_(std::move(opts)), domain_(std::move(domain)),
      mass_(domain_.num_dims()), sources_md_(1), sources_moments_(1)
  {
    int const numd = domain_.num_dims();
    rassert(numd > 0, "the pde cannot be initialized with an empty domain");

    if (options_.restarting()) {
      // more error checking is done during the file reading process
      if (not std::filesystem::exists(options_.restart_file))
        throw std::runtime_error("Cannot find file: '" + options_.restart_file.string() + "'");
    } else {
      // cold start, apply defaults and sanitize
      if (options_.start_levels.empty()) {
        if (options_.default_start_levels.empty())
          throw std::runtime_error("must specify start levels for the grid");
        else
          options_.start_levels = options_.default_start_levels;
      }

      if (options_.start_levels.size() == 1) {
        int const l = options_.start_levels.front(); // isotropic level
        if (numd > 1)
          options_.start_levels.resize(numd, l); // fill vector with l
      } else {
        if (numd != static_cast<int>(options_.start_levels.size()))
          throw std::runtime_error("the starting levels must include either a single entry "
                                   "indicating uniform/isotropic grid or one entry per dimension");
      }

      if (options_.max_levels.empty()) {
        options_.max_levels = options_.start_levels; // if unspecified, use max for start
      } else {
        if (options_.max_levels.size() == 1) {
          int const l = options_.max_levels.front(); // uniform max
          if (numd > 1)
            options_.max_levels.resize(numd, l); // fill vector with l
        } else {
          if (options_.max_levels.size() != options_.start_levels.size())
            throw std::runtime_error("the max levels must include either a single entry "
                                     "indicating uniform max or one entry per dimension");
        }
        // use the initial as max, if the max is less than the initial level
        for (int d : iindexof(numd))
          options_.max_levels[d] = std::max(options_.max_levels[d], options_.start_levels[d]);
      }

      max_level_ = *std::max_element(options_.max_levels.begin(), options_.max_levels.end());

      if (not options_.degree) {
        if (options_.default_degree)
          options_.degree = options_.default_degree.value();
        else
          throw std::runtime_error("must provide a polynomial degree with -d or default_degree");
      }

      // setting step method
      if (not options_.step_method and options_.default_step_method)
        options_.step_method = options_.default_step_method.value();

      // setting solver for the time-stepper
      if (not options_.solver and options_.default_solver)
        options_.solver = options_.default_solver.value();
      // setting up preconditioner for a possibly iterative solver
      if (not options_.precon and options_.default_precon)
        options_.precon = options_.default_precon.value();
      // setting up the solver options
      if (not options_.isolver_tolerance and options_.default_isolver_tolerance)
        options_.isolver_tolerance = options_.default_isolver_tolerance.value();
      if (not options_.isolver_iterations and options_.default_isolver_iterations)
        options_.isolver_iterations = options_.default_isolver_iterations.value();
      if (not options_.isolver_inner_iterations and options_.default_isolver_inner_iterations)
        options_.isolver_inner_iterations = options_.default_isolver_inner_iterations.value();
      // setting up the poisson solver options for a possible poisson solver
      if (not options_.poisson_precon and options_.default_poisson_precon)
        options_.poisson_precon = options_.default_poisson_precon.value();
      if (not options_.poisson_tolerance and options_.default_poisson_tolerance)
        options_.poisson_tolerance = options_.default_poisson_tolerance.value();
      if (not options_.poisson_iterations and options_.default_poisson_iterations)
        options_.poisson_iterations = options_.default_poisson_iterations.value();
    }
  }

  //! shortcut for the number of dimensions
  int num_dims() const { return domain_.num_dims(); }
  //! shortcut for the number of terms
  int num_terms() const { return static_cast<int>(terms_.size()); }
  //! indicates whether the pde was initialized with a domain
  operator bool () const { return (domain_.num_dims() > 0); }
  //! return the max level that can be used by the grid
  int max_level() const { return max_level_; }
  //! returns the degree for the polynomial basis
  int degree() const { return options_.degree.value(); }

  //! returns the options, modded to normalize
  prog_opts const &options() const { return options_; }
  //! returns the domain loaded in the constructor
  pde_domain<P> const &domain() const { return domain_; }

  //! set non-separable initial condition, can have only one
  void set_initial(md_func<P> ic_md) {
    has_interp_funcs = true;
    initial_md_ = std::move(ic_md);
  }
  //! add separable initial condition, can have multiple
  void add_initial(separable_func<P> ic) {
    rassert(ic.is_valid(), "invalid separable function for initial condition");
    rassert(ic.num_dims() == domain_.num_dims(),
            "incorrect dimension for separable function added as initial condition");
    initial_sep_.emplace_back(std::move(ic));
  }
  //! returns the separable initial conditions
  std::vector<separable_func<P>> const &ic_sep() const { return initial_sep_; }
  //! returns the non-separable initial condition
  md_func<P> const &ic_md() const { return initial_md_; }

  //! set the mass (density) of the pde
  void set_mass(mass_md<P> tmass) {
    rassert(tmass.num_dims() == num_dims(), "mass number of dimensions must match the domain");
    mass_ = std::move(tmass);
  }
  //! returns the mass term
  mass_md<P> const &mass() const { return mass_; }

  //! adding a term to the pde
  pde_scheme<P> &operator += (term_md<P> tmd) {
    this->add_term(std::move(tmd));
    return *this;
  }
  //! adding a term to the pde
  void add_term(term_md<P> tmd) {
    rassert(not tmd.mass(), "only terms in a chain can have a mass_md");
    #ifndef ASGARD_USE_GPU
    rassert(not tmd.is_gpu_interpolatory(),
            "functions with GPU interpolation signature require GPU capabilities built in ASGarD, "
            "either use the std::vector signature or recompile with -DASGARD_USE_CUDA=ON or -DASGARD_USE_ROCM=ON");
    #endif
    if (tmd.is_chain())
      rassert(not tmd.chain(0).mass(), "the 0-th term of a chain cannot have a mass_md")
    tmd.set_num_dimensions(domain_.num_dims());
    // check the dependence
    terms_.emplace_back(std::move(tmd));
    update_deps(terms_.back());
  }
  //! returns the loaded terms
  std::vector<term_md<P>> const &terms() const { return terms_; }
  //! returns the i-th term
  term_md<P> const &term(int i) const { return terms_[i]; }

  //! set non-separable right-hand-source, can have only one per term-group
  void set_source(md_func<P> smd) {
    has_interp_funcs = true;
    int const idx = std::max(current_term_group, 0); // current group index
    rassert(std::holds_alternative<std::monostate>(sources_md_[idx]),
            "cannot simultaneously set a moment and non-moment source or CPU and GPU for the same term group, "
            "either this needs to go into a separate group, e.g., imex implicit vs. explicit, "
            "or the two can be lumped into a single source");
    sources_md_[idx] = std::move(smd);
  }
  //! set non-separable right-hand-source, can have only one per term-group
  void set_source(md_gpu_func<P> smd) {
    static_assert(has_gpu_enabled<pde_scheme<P>>,
                  "using a GPU source requires a GPU backend enabled with eithe CUDA or ROCM");
    has_interp_funcs = true;
    int const idx = std::max(current_term_group, 0); // current group index
    rassert(std::holds_alternative<std::monostate>(sources_md_[idx]),
            "cannot simultaneously set a moment and non-moment source or CPU and GPU for the same term group, "
            "either this needs to go into a separate group, e.g., imex implicit vs. explicit, "
            "or the two can be lumped into a single source");
    sources_md_[idx] = std::move(smd);
  }
  //! set non-separable moment right-hand-source, can have only one per term-group
  void set_source(md_mom_func<P> fmd, std::vector<moment_id> mids) {
    rassert(fmd, "cannot add an empty moment source");
    has_interp_funcs = true;
    int const idx = std::max(current_term_group, 0); // current group index
    rassert(std::holds_alternative<std::monostate>(sources_md_[idx]),
            "cannot simultaneously set a moment and non-moment source for the same term group, "
            "either this needs to go into a separate group, e.g., imex implicit vs. explicit, "
            "or the two can be lumped into a single source");
    rassert(not mids.empty(), "cannot set a moment source without moment ids");

    sources_md_[idx] = std::move(fmd);
    sources_moments_[idx] = std::move(mids);
  }
  //! set non-separable moment right-hand-source, can have only one per term-group
  void set_source(md_mom_idx_func<P> fmd, std::vector<moment_id> mids) {
    rassert(fmd, "cannot add an empty moment source");
    has_interp_funcs = true;
    int const idx = std::max(current_term_group, 0); // current group index
    rassert(std::holds_alternative<std::monostate>(sources_md_[idx]),
            "cannot simultaneously set a moment and non-moment source for the same term group, "
            "either this needs to go into a separate group, e.g., imex implicit vs. explicit, "
            "or the two can be lumped into a single source");
    rassert(not mids.empty(), "cannot set a moment source without moment ids");
    rassert(domain_.num_pos() > 0,
            "hybrid interpolation requires a pde_domain with position dimensions");
    rassert(domain_.num_vel() > 0,
            "hybrid interpolation requires a pde_domain with velocity dimensions");
    sources_md_[idx] = std::move(fmd);
    sources_moments_[idx] = std::move(mids);
  }
  //! set non-separable moment right-hand-source, can have only one per term-group
  void set_source(md_gpu_mom_func<P> fmd, std::vector<moment_id> mids,
                  bool hybrid_interp = false) {
    static_assert(has_gpu_enabled<pde_scheme<P>>,
                  "using a GPU source requires a GPU backend enabled with eithe CUDA or ROCM");
    rassert(not hybrid_interp, "hybrid source interpolation is not implemented for GPU sources");
    rassert(fmd, "cannot add an empty moment source");
    has_interp_funcs = true;
    int const idx = std::max(current_term_group, 0); // current group index
    rassert(std::holds_alternative<std::monostate>(sources_md_[idx]),
            "cannot simultaneously set a moment and non-moment source for the same term group, "
            "either this needs to go into a separate group, e.g., imex implicit vs. explicit, "
            "or the two can be lumped into a single source");
    rassert(not mids.empty(), "cannot set a moment source without moment ids");

    sources_md_[idx] = std::move(fmd);
    sources_moments_[idx] = std::move(mids);
  }
  //! set non-separable moment right-hand-source, can have only one per term-group
  void set_source(md_gpu_mom_idx_func<P> fmd, std::vector<moment_id> mids) {
    rassert(fmd, "cannot add an empty moment source");
    has_interp_funcs = true;
    int const idx = std::max(current_term_group, 0); // current group index
    rassert(std::holds_alternative<std::monostate>(sources_md_[idx]),
            "cannot simultaneously set a moment and non-moment source for the same term group, "
            "either this needs to go into a separate group, e.g., imex implicit vs. explicit, "
            "or the two can be lumped into a single source");
    rassert(not mids.empty(), "cannot set a moment source without moment ids");
    rassert(domain_.num_pos() > 0,
            "hybrid interpolation requires a pde_domain with position dimensions");
    rassert(domain_.num_vel() > 0,
            "hybrid interpolation requires a pde_domain with velocity dimensions");
    sources_md_[idx] = std::move(fmd);
    sources_moments_[idx] = std::move(mids);
  }
  //! add separable right-hand-source, can have multiple
  void add_source(separable_func<P> smd) {
    rassert(smd.is_valid(), "invalid separable function added as source");
    rassert(smd.num_dims() == domain_.num_dims(), "invalid dimension for the added source");
    sources_sep_.emplace_back(std::move(smd));
  }
  //! add the source to the pde_scheme
  pde_scheme<P> & operator += (source<P> src) {
    std::visit([&, this](auto &&s) {
          using current_type = std::decay_t<decltype(s)>;
          if constexpr (uses_moments<current_type>) {
            if constexpr (not uses_gpu<current_type> or has_gpu_enabled<pde_scheme<P>>)
              this->set_source(std::move(s), std::move(src.mids_));
          } else if constexpr (std::is_same_v<current_type, separable_func<P>>) {
            this->add_source(std::move(s));
          } else {
            if constexpr (not uses_gpu<current_type> or has_gpu_enabled<pde_scheme<P>>)
              this->set_source(std::move(s));
          }
        }, std::move(src.func_));
    return *this;
  }
  //! add collision operator
  pde_scheme<P> &operator += (operators::lenard_bernstein_collisions lbc) {
    process<term_md<P>>(lbc);
    return *this;
  }
  //! add collision operator
  pde_scheme<P> &operator += (operators::simple_bgk_collisions bgkc) {
    process<term_md<P>>(bgkc);
    return *this;
  }
  //! returns the separable sources
  std::vector<separable_func<P>> const &source_sep() const { return sources_sep_; }
  //! returns the i-th separable sources
  separable_func<P> const &source_sep(int i) const { return sources_sep_[i]; }

  //! returns the smallest cell size in given dimension and level, , uses max-level by default
  P cell_size(dimension_id dim, int level = -1) const {
    if (level < 0)
      level = options_.max_level(dim);
    return domain_.cell_size(dim, level);
  }
  //! returns the smallest cell size across all dimensions, uses max-level by default
  P min_cell_size(int level = -1) const {
    if (level < 0)
      level = max_level_;
    return domain_.min_cell_size(level);
  }
  //! begin a new term group, returns the index-id of the new group
  int new_term_group() {
    if (current_term_group == -1) { // initialize group engine
      rassert(terms_.empty() and sources_sep_.empty(),
              "if using term-groups, new_term_group() must be called "
              "before any terms/sources are added");
      current_term_group = 0;
      mom_groups.push_back(mlist);
    } else { // new group
      finalize_term_groups();
      current_term_group ++;
      sources_md_.emplace_back(std::monostate{}); // start with no interpolation source for this group
      sources_moments_.emplace_back(); // start with no moment dependence for this group
      mom_groups.emplace_back();
    }
    return current_term_group;
  }
  //! register a moment and obtain the moment id
  moment_id register_moment(moment const &mom) {
    if (mom.is_electric()) {
      rassert(domain_.num_pos() == mom.num_dims(),
              "mismatch between the position dimensions for the domain and "
              "the dimensions of the electric field moment");
    } else {
      rassert(domain_.num_vel() == mom.num_dims(),
              "mismatch between the velocity dimensions for the domain and "
              "the dimensions of the moment");
    }

    moment_id const id = mlist.get_add_id(mom);
    if (current_term_group >= 0)
      mom_groups[current_term_group].get_add_id(mom);
    return id;
  }
  //! register an electric field moment in the specified dimension and obtain the moment id
  //! i.e. register_electric_moment(dimension_id(0)) corresponds to E_x
  moment_id register_electric_moment(dimension_id dim) {
    assert(domain_.num_pos() > 0);
    moment mom = moment::electric(dim, domain_.num_pos());
    return this->register_moment(mom);
  }
  //! return true if the pde contains an electric field moment
  bool is_electric() { return mlist.has_electric(); }
  //! returns a reference to all moments (mostly for testing)
  moments_list const &moments() const { return mlist; }
  //! returns a reference to all moments (mostly for testing)
  moments_list const &moments(group_id gid) const { return mom_groups[gid.gid]; }
  //! print the list of moments, useful for debugging
  void print_moments(std::ostream &os = std::cout) const {
    if (mom_groups.empty()) {
      os << " moments:\n";
      mlist.print(os);
      os << '\n';
    } else {
      for (size_t i = 0; i < mom_groups.size(); i++) {
        os << " moment group: " << i << '\n';
        mom_groups[i].print(os);
        os << '\n';
      }
    }
  }

  //! forces the use of IMEX time-stepping and sets the implicit and explicit modes
  void set(imex_implicit_group im, imex_explicit_group ex) {
    // the imex groups may or may not be used, based on the step method
    // hard to make this clean, especially when doing a restart
    rassert(im.gid >= -1, "setting imex groups with an invalid implicit group id");
    rassert(ex.gid >= -1, "setting imex groups with an invalid explicit group id");
    im_ = im;
    ex_ = ex;
  }
  //! returns the implicit group
  imex_implicit_group imex_im() const { return im_; }
  //! returns the explicit group
  imex_explicit_group imex_ex() const { return ex_; }

  //! set an interpolation function for adaptivity
  void set_adapt_weight(md_func_f<P> func) {
    has_interp_funcs = true;
    rassert(std::holds_alternative<std::monostate>(ref_interp_),
            "set_adapt_weight() already called, cannot set two different adapt weights");
    ref_interp_ = std::move(func);
  }
  //! set an interpolation function for adaptivity
  void set_adapt_weight(md_gpu_func_f<P> func) {
    static_assert(has_gpu_enabled<pde_scheme<P>>,
                  "using a GPU adapt weight requires a GPU backend enabled with eithe CUDA or ROCM");
    has_interp_funcs = true;
    rassert(std::holds_alternative<std::monostate>(ref_interp_),
            "set_adapt_weight() already called, cannot set two different adapt weights");
    ref_interp_ = std::move(func);
  }
  //! set an interpolation function for adaptivity
  void set_adapt_weight(md_mom_func_f<P> func, std::vector<moment_id> moments) {
    rassert(not moments.empty(), "moment function requires moments");
    rassert(std::holds_alternative<std::monostate>(ref_interp_),
            "set_adapt_weight() already called, cannot set two different adapt weights");
    has_interp_funcs = true;
    ref_interp_  = std::move(func);

    add_density_moment_if_electric(moments);
    ref_moments_ = std::move(moments);
  }
  //! set an interpolation function for adaptivity
  void set_adapt_weight(md_gpu_mom_func_f<P> func, std::vector<moment_id> moments) {
    static_assert(has_gpu_enabled<pde_scheme<P>>,
                  "using a GPU adapt weight requires a GPU backend enabled with eithe CUDA or ROCM");
    rassert(not moments.empty(), "moment function requires moments");
    rassert(std::holds_alternative<std::monostate>(ref_interp_),
            "set_adapt_weight() already called, cannot set two different adapt weights");
    has_interp_funcs = true;
    ref_interp_  = std::move(func);
    add_density_moment_if_electric(moments);
    ref_moments_ = std::move(moments);
  }

  //! set an hybrid interpolation function for adaptivity, moments will be used if provided (internal use)
  void set_adapt_hybrid(md_mom_idx_func<P> func, std::vector<moment_id> moments = {}) {
    rassert(domain_.num_pos() > 0,
            "hybrid interpolation requires a pde_domain with position dimensions");
    rassert(domain_.num_vel() > 0,
            "hybrid interpolation requires a pde_domain with velocity dimensions");
    rassert(std::holds_alternative<std::monostate>(ref_hybrid_),
            "hybrid refinement source has already been added, cannot have two");
    has_interp_funcs = true;
    ref_hybrid_ = std::move(func);
    add_density_moment_if_electric(moments);
    ref_hybrid_moms_ = std::move(moments);
  }
  //! set an hybrid interpolation function for adaptivity, moments will be used if provided (internal use)
  void set_adapt_hybrid(md_gpu_mom_idx_func<P> func, std::vector<moment_id> moments = {}) {
    static_assert(has_gpu_enabled<pde_scheme<P>>,
                  "using a GPU hybrid adapt weight requires a GPU backend enabled with either CUDA or ROCM");
    rassert(domain_.num_pos() > 0,
            "hybrid interpolation requires a pde_domain with position dimensions");
    rassert(domain_.num_vel() > 0,
            "hybrid interpolation requires a pde_domain with velocity dimensions");
    rassert(std::holds_alternative<std::monostate>(ref_hybrid_),
            "hybrid refinement source has already been added, cannot have two");
    has_interp_funcs = true;
    ref_hybrid_ = std::move(func);
    add_density_moment_if_electric(moments);
    ref_hybrid_moms_ = std::move(moments);
  }

  //! adds adaptive weight corresponding to the operator
  void set_adapt_weight(operators::lenard_bernstein_collisions lbc) {
    process<source<P>>(lbc);
  }
  //! adds adaptive weight corresponding to the operator
  void set_adapt_weight(operators::simple_bgk_collisions bgkc) {
    process<source<P>>(bgkc);
  }

  //! allows writer to save/load the pde and options
  friend class h5manager<P>;
  //! allows the term_manager to access the terms
  friend struct term_manager<P>;
  //! allows the discretization_manager to access the options
  friend class discretization_manager<P>;
  //! allows the refinement_manager to access the ref_ members
  friend class refinement_manager<P>;

private:
  //! internal use, finalize the group data-structures
  void finalize_term_groups() {
    if (current_term_group == -1) // no groups being used
      return;
    if (current_term_group == 0) {
      term_groups.emplace_back(0, static_cast<int>(terms_.size()));
      source_groups.emplace_back(0, static_cast<int>(sources_sep_.size()));
    } else {
      term_groups.emplace_back(term_groups.back().end(), static_cast<int>(terms_.size()));
      source_groups.emplace_back(source_groups.back().end(),
                                 static_cast<int>(sources_sep_.size()));
    }
  }
  //! returns the total number of terms, counting the terms in the chains
  int count_all_terms() const {
    int n = 0;
    for (auto const &t : terms_)
      n += (t.is_chain()) ? t.num_chain() : 1;
    return n;
  }
  //! returns the maximum length of the chain
  int max_term_chain() const {
    int c = 1;
    for (auto const &t : terms_)
      if (t.is_chain())
        c = std::max(c, t.num_chain());
    return c;
  }
  //! updates the moment dependence based on the term just added
  void update_deps(term_md<P> &tmd);

  void add_density_moment_if_electric(std::vector<moment_id> &moments)
  {
    auto is_el = [&](moment_id mid) -> bool { return (mlist[mid].is_electric()); };

    if (std::any_of(moments.begin(), moments.end(), is_el))
      moments.push_back(mlist.get_id(moment::zero(domain_.num_vel())));
  }

  //! process the operator, opmode is either term_md or source for operator or adapt weight
  template<typename opmode>
  void process(operators::lenard_bernstein_collisions lbc);
  //! process the operator, opmode is either term_md or source for operator or adapt weight
  template<typename opmode>
  void process(operators::simple_bgk_collisions bgk);

  prog_opts options_;
  pde_domain<P> domain_;
  int max_level_ = 1;

  bool has_interp_funcs = false;
  bool has_interp_bc = false;

  md_func<P> initial_md_;
  std::vector<separable_func<P>> initial_sep_;

  mass_md<P> mass_;
  std::vector<term_md<P>> terms_;

  std::vector<separable_func<P>> sources_sep_;
  std::vector<md_source_func<P>> sources_md_;
  std::vector<std::vector<moment_id>> sources_moments_;

  int current_term_group = -1;
  std::vector<irange> term_groups;
  std::vector<irange> source_groups;

  imex_implicit_group im_;
  imex_explicit_group ex_;

  std::vector<moments_list> mom_groups;
  moments_list mlist;

  md_field_func<P> ref_interp_;
  std::vector<moment_id> ref_moments_;
  md_hybrid_func<P> ref_hybrid_;
  std::vector<moment_id> ref_hybrid_moms_;
};

} // namespace asgard

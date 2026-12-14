#include "asgard_reconstruct.hpp"

// #include "asgard_kronmult.hpp"
#include "asgard_wavelet_basis.hpp"

namespace asgard
{

template<typename precision>
reconstruct_solution::reconstruct_solution(
    int dims, int64_t num_cells, int const asg_cells[],
    int degree, precision const solution[])
    : pdof_(degree + 1), block_size_(fm::ipow(pdof_, dims)), domain_scale(1.0)
{
  inv_slope.fill(1);
  shift.fill(0);

  cells_ = indexset(dims, std::vector<int>(asg_cells, asg_cells + dims * num_cells));

  if constexpr (is_double<precision>) {
    coeff_ = std::vector<double>(solution, solution + num_cells * block_size_);
  } else {
    coeff_.resize(num_cells * block_size_);
    std::copy_n(solution, coeff_.size(), coeff_.data()); // converts floats to doubles
  }

  // analyze the graph and prepare cache data
  build_tree();

  // prepare the wavelet basis, if using general degree
  if (degree >= 3)
  {
    // using coefficient matrices for the left/right wavelets
    // and scale factors for the legendre basis
    // legendre calculation uses recurence relation, so we only need the scale
    wavelets.resize(2 * pdof_ * pdof_ + pdof_);
    wleft  = wavelets.data() + pdof_;
    wright = wleft + pdof_ * pdof_;

    // first pdof_ entries are the scale factors of the
    // orthogonal Legendre polynomials on the interval (0, 1)
    wavelets[0] = 1.0;
    for (int i = 1; i < pdof_; i++)
      wavelets[i] = std::sqrt(2.0 * i + 1.0);

    auto leg = legendre::poly<double>(degree);

    auto wavs = legendre::wavelet_poly(leg, degree);

    // the wavs coefficients are contiguous for a given wavelet
    // but the basis_value() will access in a different pattern
    // hence we transpose the data for faster simd use later on
    double *w = wleft;
    for (auto i : indexof<int>(pdof_))
      for (auto j : indexof<int>(pdof_))
        *w++ = wavs[j][i];
    // copy the right coefficients
    for (auto i : indexof<int>(pdof_))
      for (auto j : indexof<int>(pdof_))
        *w++ = wavs[j][i + pdof_];
  }
}

void reconstruct_solution::set_domain_bounds(double const amin[], double const amax[])
{
  domain_scale = 1.0;
  for (int d = 0; d < cells_.num_dimensions(); d++)
  {
    shift[d]    = amin[d];
    double size = amax[d] - amin[d];

    inv_slope[d]  = 1.0 / size;
    domain_scale *= size;
  }
  domain_scale = 1.0 / std::sqrt(domain_scale);
}

void reconstruct_solution::cell_centers(double x[]) const
{
  span2d<double> xn(num_dimensions(), num_cells(), x);

  int const &num_dimensions = cells_.num_dimensions();
  std::array<double, max_num_dimensions> slope;

  ASGARD_OMP_SIMD
  for (int d = 0; d < num_dimensions; d++)
    slope[d] = 1.0 / inv_slope[d];

  #pragma omp parallel for
  for (int i = 0; i < num_cells(); i++)
  {
    for (auto d : indexof<int>(num_dimensions))
    {
      int p    = cells_[i][d];

      if (p == 0)
        xn[i][d] = shift[d] + 0.5 * slope[d];
      else
      {
        double p2l2 = static_cast<double>(fm::ipow2_log2(p));
        xn[i][d]    = slope[d] * ((0.5 + p) / p2l2 - 1.0) + shift[d];
      }
    }
  }
}

template<int degree>
void reconstruct_solution::reconstruct(double const x[], int num_x, double y[]) const
{
  int const num_dimensions = cells_.num_dimensions();
  span2d<double const> x2d(num_dimensions, num_x, x);
#pragma omp parallel
{
  std::array<double, max_num_dimensions> xn;
#pragma omp for
  for (int i = 0; i < num_x; i++)
  {
    for (int d : indexof<int>(num_dimensions))
      xn[d] = inv_slope[d] * (x2d[i][d] - shift[d]);
    y[i] = domain_scale * walk_trees<degree>(xn.data());
  }
}
}

void reconstruct_solution::reconstruct(double const x[], int num_x, double y[]) const
{
  switch (pdof_ - 1)
  {
  case 0:
    reconstruct<0>(x, num_x, y);
    break;
  case 1:
    reconstruct<1>(x, num_x, y);
    break;
  case 2:
    reconstruct<2>(x, num_x, y);
    break;
  default:
    reconstruct<-1>(x, num_x, y);
  }
}

vector2d<int> reconstruct_solution::compute_dag_down() const
{
  int constexpr max_1d_kids = 2; // change for a different hierarchy

  int const num_dims      = cells_.num_dimensions();
  int64_t const num_cells = cells_.num_indexes();

  vector2d<int> kids(num_dims * max_1d_kids, num_cells);

#pragma omp parallel
{
  std::array<int, max_num_dimensions> kid;

#pragma omp for
  for (int64_t i = 0; i < num_cells; i++)
  {
    std::copy_n(cells_[i], num_dims, kid.data());
    int *family = kids[i];

    for (int j = 0; j < num_dims; j++)
    {
      int const current = kid[j];
      if (current == 0)
      {
        kid[j]    = 1;
        *family++ = cells_.find(kid);
        *family++ = -1;
      }
      else
      {
        kid[j]    = 2 * current;
        *family++ = cells_.find(kid);
        ++kid[j];
        *family++ = cells_.find(kid);
      }
      kid[j] = current;
    } // for j - num_dims
  } // #pragma omp for
} // #pragma omp parallel
  return kids;
}

std::pair<std::vector<int>, int> reconstruct_solution::compute_levels() const
{
  int num_dimensions = cells_.num_dimensions();
  int64_t num_cells  = cells_.num_indexes();

  auto level1d = [](int p) -> int {
    return fm::intlog2(p) + ((p > 0) ? 1 : 0);
  };

  std::vector<int> level(num_cells);
  int max_level = 0;
  #pragma omp parallel
  {
    int local_max = 0;

    #pragma omp for schedule(static)
    for (int64_t i = 0; i < num_cells; i++)
    {
      int const *p = cells_[i];

      int l = level1d(p[0]);
      if (local_max < l)
        local_max = l;
      level[i] = l;
      for (int j = 1; j < num_dimensions; j++) {
        l = level1d(p[j]);
        if (local_max < l)
          local_max = l;
        level[i] += l;
      }
      if (local_max < level[i])
        local_max = level[i];
    }

    #pragma omp critical
    {
      if (max_level < local_max)
        max_level = local_max;
    }
  }

  return std::make_pair(level, max_level);
}

void reconstruct_solution::build_tree()
{
  vector2d<int> kids      = compute_dag_down();
  auto [level, max_level] = compute_levels();

  int max_kids      = static_cast<int>(kids.stride());
  int64_t num_cells = cells_.num_indexes();
  vector2d<int> tree(max_kids, std::vector<int>(max_kids * num_cells, -1));

  std::vector<bool> free(num_cells, true);

  // monkey business here:
  // monkeys are cute animals that are very good at moving around the branches
  //   of trees or meshed branches of jungles that can form complex graphs
  // monkey_count indicates the offset of the current branch that the monkey
  //   is holding and will process recursively
  // monkey_tail always points the branch that the monkey came from

  // at level 31 we overflow the 32-bit int, no need for more
  std::array<int, 64> workspace;
  int *monkey_count = workspace.data();
  int *monkey_tail  = workspace.data() + max_level + 1;

  roots.clear();
  int next_root = 0; // index at 0 is always the zero-index and the first root

  while (next_root != -1)
  {
    roots.push_back(next_root);
    free[next_root] = false;

    monkey_tail[0] = next_root;
    monkey_count[0] = 0;
    size_t current = 0;

    while (monkey_count[0] < max_kids){
      if (monkey_count[current] < max_kids){
        int kid = kids[monkey_tail[current]][monkey_count[current]];
        if (kid == -1 or not free[kid]){
          monkey_count[current]++; // no kid, keep counting
        }else{
          tree[monkey_tail[current]][monkey_count[current]] = kid;
          monkey_count[++current] = 0;
          monkey_tail[current] = kid;
          free[kid] = false;
        }
      }else{
        monkey_count[--current]++; // done with all kids here
      }
    }

    next_root = -1;
    int next_level = 32;
    for (int64_t i = 0; i < num_cells; i++){
      if (free[i] and level[i] < next_level){
        next_root  = i;
        next_level = level[i];
      }
    }
  }

  pntr.resize(num_cells + 1, 0);
  for (int64_t i = 0; i < num_cells; i++)
    pntr[i + 1] = pntr[i] + std::count_if(tree[i], tree[i] + max_kids, [](int k)->bool{ return (k > -1); });

  indx.resize(std::max(pntr[num_cells], 1));
  std::copy_if(tree[0], tree[0] + tree.total_size(), indx.begin(), [](int t)->bool{ return (t > -1); });
}

template<int degree>
reconstruct_solution::supported_value
reconstruct_solution::basis_value(int const p[], double const x[],
                                   double const c[], vector2d<double> &scratch) const
{
  // degree 0, 1, and 2 are hard-coded as analytic formulas
  // degree -1 means that we are using general degree and should use pdof_
  static_assert(degree >= -1 and degree <= 2,
                "unsupported degree, use 0, 1, 2 for analytic expressions, "
                "and degree -1 for the general case");

  // first translate the x values to normalized values for the given cell
  std::array<double, max_num_dimensions> xn;
  double w = 1.0;
  int const &num_dimensions = cells_.num_dimensions();
  for (auto d : indexof<int>(num_dimensions))
  {
    int p2l2 = 1;
    double wd = 1.0;
    int pd = p[d];
    {
      while (pd >>= 1)
      {
        p2l2 <<= 1;
        wd *= 1.41421356237309505; // sqrt(2.0)
      }
    }

    w *= wd;
    xn[d] = (p[d] > 1) ? (p2l2 * (x[d] + 1.0) - p[d]) : x[d];

    // the right-edge formula returns false if p[d] is 0, 1, or p[d] + 1 is a power of 2
    bool const not_right_edge = (p[d] > 1 and ((p[d] + 1) & p[d]) != 0);
    // analytic formula work on (0, 1), general degree uses a shift to (-1, 1)
    if constexpr (degree == -1)
    {
      xn[d] = 2.0 * xn[d] - 1.0;
      if (xn[d] < -1.0 or (not_right_edge and xn[d] >= 1.0))
        return unsupported_value{};
    }
    else
    {
      // if the normalized point is out of bounds, return no-value
      if (xn[d] < 0.0 or (not_right_edge and xn[d] >= 1.0))
        return unsupported_value{};
    }
  }

  // loop over all the basis inside the cell
  if constexpr (degree == -1) // general case
  {
    // find the values of all basis functions at different x[d]
    for (auto d : indexof<int>(num_dimensions))
    {
      double *vals = scratch[d];
      if (p[d] == 0)
      { // Legendre basis, using recurence relationship
        double lmm = 1.0;
        double lm = xn[d];
        vals[0] = 1.0;
        vals[1] = lm * wavelets[1];
        for (int n = 2; n < pdof_; n++)
        {
          double l = ((2 * n - 1) * xn[d] * lm - (n - 1) * lmm) / static_cast<double>(n);
          vals[n] = l * wavelets[n];
          lmm = lm;
          lm = l;
        }
      }
      else
      {
        if (xn[d] < 0.0)
        {
          std::copy_n(wleft, pdof_, vals);
          double mono = xn[d];
          for (int i = 1; i < pdof_; i++)
          {
            ASGARD_OMP_SIMD
            for (int j = 0; j < pdof_; j++)
              vals[j] += mono * wleft[i * pdof_ + j];
            mono *= xn[d];
          }
        }
        else
        {
          std::copy_n(wright, pdof_, vals);
          double mono = xn[d];
          for (int i = 1; i < pdof_; i++)
          {
            ASGARD_OMP_SIMD
            for (int j = 0; j < pdof_; j++)
              vals[j] += mono * wright[i * pdof_ + j];
            mono *= xn[d];
          }
        }
      }
    }

    double sum = 0.0;
    for (auto i : indexof<int>(block_size_))
    {
      int t = i;
      double v = w;
      for (int d = num_dimensions - 1; d >= 0; d--)
      {
        v *= scratch[d][t % pdof_];
        t /= pdof_;
      }

      sum += v * c[i];
    }

    return supported_value{sum};
  }
  else if constexpr (degree == 2)
  {
    // this is an alternative to scratch, sits on the stack
    std::array<std::array<double, 3>, max_num_dimensions> vals;
    for (auto d : indexof<int>(num_dimensions))
    {
      if (p[d] == 0)
      {
        vals[d][0] = legendre::quadratic<double>::pleg0(xn[d]);
        vals[d][1] = legendre::quadratic<double>::pleg1(xn[d]);
        vals[d][2] = legendre::quadratic<double>::pleg2(xn[d]);
      }
      else
      {
        if (xn[d] < 0.5)
        {
          vals[d][0] = legendre::quadratic<double>::pwav0L(xn[d]);
          vals[d][1] = legendre::quadratic<double>::pwav1L(xn[d]);
          vals[d][2] = legendre::quadratic<double>::pwav2L(xn[d]);
        }
        else
        {
          vals[d][0] = legendre::quadratic<double>::pwav0R(xn[d]);
          vals[d][1] = legendre::quadratic<double>::pwav1R(xn[d]);
          vals[d][2] = legendre::quadratic<double>::pwav2R(xn[d]);
        }
      }
    }

    double sum = 0.0;
    for (auto i : indexof<int>(block_size_))
    {
      int t = i;
      double v = w;
      for (int d = num_dimensions - 1; d >= 0; d--)
      {
        v *= vals[d][t % 3];
        t /= 3;
      }

      sum += v * c[i];
    }

    return supported_value{sum};
  }
  else if constexpr (degree == 1)
  {
    // this is an alternative to scratch, sits on the stack
    std::array<std::array<double, 2>, max_num_dimensions> vals;
    for (auto d : indexof<int>(num_dimensions))
    {
      if (p[d] == 0)
      {
        vals[d][0] = 1.0;
        vals[d][1] = legendre::linear<double>::pleg1(xn[d]);
      }
      else
      {
        if (xn[d] < 0.5)
        {
          vals[d][0] = legendre::linear<double>::pwav0L(xn[d]);
          vals[d][1] = legendre::linear<double>::pwav1L(xn[d]);
        }
        else
        {
          vals[d][0] = legendre::linear<double>::pwav0R(xn[d]);
          vals[d][1] = legendre::linear<double>::pwav1R(xn[d]);
        }
      }
    }

    double sum = 0.0;
    for (int i = 0; i < block_size_; i++)
    {
      int t = i;
      double v = w;
      for (int d = num_dimensions - 1; d >= 0; d--)
      {
        v *= vals[d][t % 2];
        t /= 2;
      }

      sum += v * c[i];
    }

    return supported_value{sum};
  }
  else // degree == 0
  {
    int v = 1;
    for (auto d : indexof<int>(num_dimensions))
      if (p[d] > 0 and xn[d] < 0.5)
        v = -v;

    return supported_value{c[0] * w * v};
  }
}

template<int degree>
double reconstruct_solution::walk_trees(double const x[]) const
{
  vector2d<double> workspace;
  if constexpr (degree == -1)
    workspace = vector2d<double>(pdof_, cells_.num_dimensions());

  std::array<int, 31> monkey_count;
  std::array<int, 31> monkey_tail;

  supported_value basis;
  double result = 0;

  for(const auto &r : roots){
    basis = basis_value<degree>(cells_[r], x, coeff_.data() + r * block_size_,
                                workspace);

    if (basis)
    {
      result += basis();

      int current = 0;
      monkey_tail[0] = r;
      monkey_count[0] = pntr[r];

      while (monkey_count[0] < pntr[monkey_tail[0] + 1])
      {
        if (monkey_count[current] < pntr[monkey_tail[current]+1]){
          int const p = indx[monkey_count[current]];
          basis = basis_value<degree>(cells_[p], x, coeff_.data() + p * block_size_,
                                      workspace);

          if (basis)
          {
            result += basis();

            monkey_tail[++current] = p;
            monkey_count[current] = pntr[p];
          }else{
            monkey_count[current]++;
          }
        }else{
          monkey_count[--current]++;
        }
      }
    }
  }

  return result;
}

#ifdef ASGARD_ENABLE_DOUBLE
template reconstruct_solution::reconstruct_solution(int, int64_t, int const[], int, double const[]);
#endif

#ifdef ASGARD_ENABLE_FLOAT
template reconstruct_solution::reconstruct_solution(int, int64_t, int const[], int, float const[]);
#endif

} // namespace asgard

extern "C"
{

void *asgard_make_dreconstruct_solution(
    int dims, int64_t num_cells, int const asg_cells[],
    int degree, double const solution[])
{
  return reinterpret_cast<void *>(new asgard::reconstruct_solution(
      dims, num_cells, asg_cells, degree, solution));
}
void *asgard_make_freconstruct_solution(
    int dims, int64_t num_cells, int const asg_cells[],
    int degree, float const solution[])
{
  return reinterpret_cast<void *>(new asgard::reconstruct_solution(
      dims, num_cells, asg_cells, degree, solution));
}

void asgard_pydelete_reconstruct_solution(void *pntr)
{
  delete reinterpret_cast<asgard::reconstruct_solution *>(pntr);
}
void asgard_delete_reconstruct_solution(void **pntr)
{
  asgard_pydelete_reconstruct_solution(*pntr);
  *pntr = nullptr;
}

void asgard_reconstruct_solution_setbounds(void *pntr, double const amin[],
                                           double const amax[])
{
  reinterpret_cast<asgard::reconstruct_solution *>(pntr)->set_domain_bounds(amin, amax);
}

void asgard_reconstruct_solution(void const *pntr, double const x[], int num_x, double y[])
{
  reinterpret_cast<asgard::reconstruct_solution const *>(pntr)->reconstruct(x, num_x, y);
}

void asgard_reconstruct_cell_centers(void const *pntr, double x[])
{
  reinterpret_cast<asgard::reconstruct_solution const *>(pntr)->cell_centers(x);
}

void asgard_print_version_help()
{
  asgard::prog_opts::print_version_help();
}

} // extern "C"

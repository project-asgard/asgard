#pragma once

#include "asgard_compute_cpu.hpp"

#ifdef ASGARD_USE_CUDA
#include "asgard_compute_cuda.hpp"
#endif
#ifdef ASGARD_USE_ROCM
#include "asgard_compute_rocm.hpp"
#endif

namespace asgard
{

#ifdef ASGARD_USE_GPU
namespace gpu
{

// forward declaration used by the const-version of wrap-array
template<typename T> class vector;

/*!
 * \brief strong type for a raw-array located on the gpu
 *
 * This allows for easier overloads and less ambiguity between the CPU and GPU arrays.
 * A gpu::vector can be automatically converted to a gpu::wrap_array which is
 * just a strong type around a pointer that has to sit in GPU memory.
 * The wrap-array is just a pointer (non-owning) and should be passed by value, as opposed
 * to an owning gpu::vector that should be passed by reference or const-reference.
 *
 * Allowed conversions:
 * \code
 *   // converts automatically with user defined functions
 *   gpu::vector<T>       -> wrap_array<T>, wrap_array<const T>
 *   const gpu::vector<T> -> wrap_array<const T>
 *   wrap_array<T>        -> wrap_array<const T>
 *
 *   gpu::vector<T> x;
 *   wrap_array<T> wrap_x = x;
 *
 *   gpu::vector<double> y = compute_some_gpu_vector(...);
 *   assert(y.size() >= 1);
 *   double first_entry = [&](wrap_array<T const> data) -> double {
 *       double res = 0;
 *       data.copy_to_host(1, &res);
 *       return res;
 *     } ( y );
 *
 *
 *   // conversion using explicit constructor
 *   T *       -> wrap_array<T>, wrap_array<const T>
 *   const T * -> wrap_array<const T>
 *
 *   T *y = cudaMalloc(...);
 *   compute_result_into(y, ... );
 *   double first_entry = [&](wrap_array<T const> data) -> double {
 *       double res = 0;
 *       data.copy_to_host(1, &res);
 *       return res;
 *     } ( wrap_array<T const>{y} );
 *
 *   // retrieve the raw pointer using the call operator ()
 *   T *y = cudaMalloc(...);
 *   assert(wrap_array<T const>{y}() == y);
 *
 * \endcode
 *
 * \b Reasoning: The internal API of ASGarD needs to handle data on the CPU and GPU and in both
 * owning and non-owning mode. The CPU owned data is stored in std::vector and raw arrays are
 * used for CPU non-owned data. The GPU owned data is given by the gpu::vector, which leaves
 * open the question about the non-owned data sitting explicitly on the GPU.
 * At first, gpu::vector references were used throughout the code without explicit non-owning mode,
 * but the vector comes with know size and this started creating misleading logic when vector
 * of size N is used for a function call that requires M << N, e.g., kronmult operations
 * on the position grid as opposed to the entire position + velocity grid.
 *
 * On the CPU side, std::vector keeps track of capacity, which allows for cheap downsizing and
 * then restoring the original size, which only the added cost of zeroing out the additional space.
 * However, keeping persistent capacity increases the memory footprint and that can cause issues
 * on the GPU (much more so than on the CPU), the gpu::vector never keeps more capacity than
 * the current size. Thus, many moment and moment related algorithms were converted to using
 * non-owning raw pointers on the GPU, but that led to ambiguity with CPU pointers.
 * An attempt was made to implement a wrapper that can create a smaller vector from an existing one,
 * then grant "temporary" dual ownership and manually (RAII style) clearing that before the small
 * vector was destroyed out of scope. This caused a bug, since the smaller vector did not "know"
 * that it doesn't own the data. Modifying the gpu::vector to where it "knows" it's mode is not
 * a reasonable thing to do.
 *
 * Thus, we create the wrap_array<P> and wrap_array<P const> that a strong types for non-const
 * and const pointers. The gpu::vector objects can automatically convert to wrap-arrays,
 * since that does not create ambiguity regarding where the data resides.
 * The wrap-arrays are not owning and don't "know" their size, the size has to be inferred from
 * the specific algorithm and reasonable use of assert() statements should be used at the time
 * the of the creation of the array.
 *
 * For now, we do not push this to the user and user provided functions on the GPU take raw-pointers.
 */
template<typename T, typename = void>
struct wrap_array {
  //! wrap the array, d MUST point to data on the device (nullptr is OK)
  explicit wrap_array(T *d) : data(d) {}
  //! copy constructor (aliases)
  wrap_array(wrap_array const &) = default;
  //! copy assignment (aliases)
  wrap_array &operator =(wrap_array const &) = default;
  //! automatically convert non-const to const array
  operator wrap_array<T const> () const { return wrap_array<T const>{data}; }
  //! returns the data
  T *operator() () { return data; }
  //! returns the data, const
  T const *operator() () const { return data; }
  //! returns the data
  operator T *() { return data; }
  //! returns the data, const
  operator T const *() const { return data; }
  //! copy n-entries to host
  void copy_to_host(int64_t num, T x[]) const {
    gpu::memcopy_dev2host(num, data, x);
  }
  //! copy n-entries to host
  void copy_to_host(int64_t num, std::vector<T> &x) const {
    x.resize(num);
    gpu::memcopy_dev2host(num, data, x.data());
  }
  //! copy n-entries to host
  std::vector<T> copy_to_host(int64_t num) const {
    std::vector<T> x;
    this->copy_to_host(num, x);
    return x;
  }
  //! copy n-entries from the host, no array bounds checked here, no resizing
  void copy_from_host(int64_t num, T const x[]) {
    gpu::memcopy_host2dev(num, x, data);
  }
  //! copy n-entries from the host, no array bounds checked here
  void copy_from_host(int64_t num, std::vector<T> const &x) {
    gpu::memcopy_host2dev(num, x.data(), data);
  }
  //! copy the entire vector from the cpu, no array bounds checked here
  void copy_from_host(std::vector<T> const &x) {
    this->copy_from_host(static_cast<int64_t>(x.size()), x);
  }
  //! copy the entire vector from the cpu, no array bounds checked here
  wrap_array &operator = (std::vector<T> const &x) {
    this->copy_from_host(x);
    return *this;
  }
  //! copy device-to-device, making a fake template lowers the precedence and avoids a conflict
  template<typename = void>
  void copy_from_device(int64_t num, wrap_array<T> const other) {
    gpu::memcopy_dev2dev(num, other(), data);
  }
  //! copy device-to-device
  void copy_from_device(int64_t num, wrap_array<T const> const other) {
    gpu::memcopy_dev2dev(num, other(), data);
  }
  //! hols the data
  T *data = nullptr;
};
/*!
 * \brief strong type for a raw-array located on the gpum const specialization
 *
 * This specialization wraps around an array that is const and helps ensure const-correctness
 * at the compiler level.
 */
template<typename T>
struct wrap_array<T, std::enable_if_t<std::is_const_v<T>>> {
  explicit wrap_array(T *d) : data(d) {}
  //! copy constructor (aliases)
  wrap_array(wrap_array const &) = default;
  //! copy assignment (aliases)
  wrap_array &operator =(wrap_array const &) = default;
  //! copy assignment from const wrap-array (aliases)
  wrap_array<T> &operator =(wrap_array<T> const &other) {
    data = other.data;
    return *this;
  }
  //! copy assignment from non-const wrap-array (aliases)
  wrap_array &operator =(wrap_array<std::remove_const_t<T>> const &other) {
    data = other.data;
    return *this;
  }
  //! copy assignment from gpu::vector
  wrap_array &operator =(vector<std::remove_const_t<T>> const &other) {
    data = other.data();
    return *this;
  }
  //! returns the data, const
  T *operator() () const { return data; }
  //! returns the data, const
  operator T *() const { return data; }
  //! copy n-entries to host
  void copy_to_host(int64_t num, T x[]) const {
    gpu::memcopy_dev2host(num, data, x);
  }
  //! copy n-entries to host
  void copy_to_host(int64_t num, std::vector<T> &x) const {
    x.resize(num);
    gpu::memcopy_dev2host(num, data, x.data());
  }
  //! copy n-entries to host
  std::vector<T> copy_to_host(int64_t num) const {
    std::vector<T> x;
    this->copy_to_host(num, x);
    return x;
  }
  //! hols the data
  T *data;
};

/*!
 * \brief Simple container for GPU data, interoperable with std::vector
 *
 * This simple container allows for RAII memory management,
 * resizing (without relocating the data) and easy copy from/to std::vector
 */
template<typename T>
class vector
{
public:
  //! \brief The value type.
  using value_type = T;
  //! \brief Construct an empty vector.
  vector() = default;
  //! \brief Free all resouces.
  ~vector() {
    if (data_ != nullptr)
      gpu::memfree(data_);
  }
  //! \brief Construct a vector with given size.
  explicit vector(int64_t size)
  {
    this->resize(size);
  }
  //! \brief Move-constructor.
  vector(vector<T> &&other)
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0))
  {}
  //! \brief Move-assignment.
  vector &operator=(vector<T> &&other)
  {
    vector<T> temp(std::move(other));
    std::swap(data_, temp.data_);
    std::swap(size_, temp.size_);
    return *this;
  }
  //! \brief Copy-constructor.
  vector(vector<T> const &other) : vector()
  {
    *this = other;
  }
  //! \brief Copy-assignment.
  vector<T> &operator=(vector<T> const &other)
  {
    this->resize(other.size());
    gpu::memcopy_dev2dev(size_, other.data_, data_);
    return *this;
  }
  //! \brief Constructor that copies from an existing std::vector
  explicit vector(std::vector<T> const &other) : vector()
  {
    *this = other;
  }
  //! \brief Copy the data from the std::vector
  vector<T> &operator=(std::vector<T> const &other)
  {
    // tools::time_event perf_("copy-from-std::vector");
    this->resize(other.size());
    gpu::memcopy_host2dev(size_, other.data(), data_);
    return *this;
  }
  //! \brief Does not rellocate the data, i.e., if size changes all old data is lost.
  void resize(int64_t new_size)
  {
    assert(new_size >= 0);
    if (new_size != size_)
    {
      if (data_ != nullptr)
        gpu::memfree(data_);
      data_ = gpu::memalloc<T>(new_size);
      size_ = new_size;
    }
  }
  //! \brief Returns the number of elements inside the vector.
  int64_t size() const { return size_; }
  //! \brief Returns true if the size is zero, false otherwise.
  bool empty() const { return (size_ == 0); }
  //! \brief Clears all content.
  void clear() { this->resize(0); }
  //! \brief Returns pointer to the first stored element.
  T *data() { return data_; }
  //! \brief Returns const pointer to the first stored element.
  T const *data() const { return data_; }
  //! \brief Copy to a device array, the destination must be large enough
  void copy_to_device(T *destination) const {
    gpu::memcopy_dev2dev(size_, data_, destination);
  }
  //! \brief Copy to a host array, the destination must be large enough
  void copy_to_host(T *destination) const {
    // tools::time_event perf_("copy-to-host");
    gpu::memcopy_dev2host(size_, data_, destination);
  }
  //! \brief Copy number of entries to a host array, the destination must be large enough
  void copy_to_host(int64_t num, T *destination) const {
    // tools::time_event perf_("copy-to-host");
    gpu::memcopy_dev2host(num, data_, destination);
  }
  //! \brief Copy to a std::vector on the host.
  void copy_to_host(std::vector<T> &destination) const
  {
    // tools::time_event perf_("copy-resize-to-host");
    destination.resize(size_);
    this->copy_to_host(destination.data());
  }
  //! \brief Copy to a std::vector on the host.
  std::vector<T> copy_to_host() const
  {
    std::vector<T> result(size_);
    this->copy_to_host(result.data());
    return result;
  }
  //! \brief Copy from a host array, the source must contain enough data
  void copy_from_host(int64_t num, T const source[]) {
    assert(num <= size_);
    gpu::memcopy_host2dev(num, source, data_);
  }
  //! \brief Custom conversion, so we can use in place of a gpu::wrap_array
  operator gpu::wrap_array<T>() { return gpu::wrap_array<T>{data_}; }
  //! \brief Custom conversion, so we can use in place of a gpu::wrap_array
  operator gpu::wrap_array<T const>() const { return gpu::wrap_array<T const>{data_}; }

  //! non-owning mode, no safeguards, make sure resize is not called with new size and release before destruct
  vector(T *d, int64_t s) : data_(d), size_(s) {}
  //! release without destruction
  T *release() {
    size_ = 0;
    return std::exchange(data_, nullptr);
  }

private:
  T *data_ = nullptr;
  int64_t size_ = 0;
};

//! \brief Transfer data between devices, assumes that compute->set_device(dest_dev)
template<typename T>
void mcopy(device src_dev, vector<T> const &src, device dest_dev, vector<T> &dest) {
  assert(src.size() == dest.size());
  mcopy(dest.size(), src_dev, src.data(), dest_dev, dest.data());
}
//! \brief Transfer data between devices, assumes that compute->set_device(dest_dev)
template<typename T>
void mcopy(device src_dev, T const src[], device dest_dev, vector<T> &dest) {
  mcopy(dest.size(), src_dev, src, dest_dev, dest.data());
}
//! \brief Copy data to the CPU and dump for debugging
template<typename P>
void dump(int n, P const x[], std::string message = "") {
  std::vector<P> cpu(n);
  memcopy_dev2host(n, x, cpu.data());
  tools::dump(cpu, message);
}

template<typename T>
inline void memcopy_dev2dev(int64_t num, wrap_array<T const> src, wrap_array<T> dest) {
  memcopy_dev2dev(num, src(), dest());
}

template<typename T>
inline void memcopy_host2dev(int64_t num, T const *src, wrap_array<T> dest) {
  memcopy_host2dev(num, src, dest());
}

template<typename T>
inline void memcopy_dev2host(int64_t num, wrap_array<T const> src, T *dest) {
  memcopy_dev2host(num, src(), dest);
}
template<typename T>
inline void memcopy_dev2host(int64_t num, wrap_array<T> src, T *dest) {
  memcopy_dev2host(num, src(), dest);
}

} // namespace gpu
#endif

/*!
 * \brief Holds general information about the compute resources
 *
 * Singleton class holding meta information about the CPU and GPU resources,
 * number of threads, number of GPUs, allows easy access to BLAS on both
 * CPU and GPU, etc.
 * The main goal of this class is to allow easy use of multiple GPUs handling
 * the corresponding streams and queues, managing memory, and so on.
 */
class __signleton_compute_resources {
public:
  //! initialize the compute engine, call once per application
  __signleton_compute_resources();

  //! return the number of usable GPU devices
  int num_gpus() const { return num_gpus_; }
  //! returns true if there is an available GPU
  bool has_gpu() const { return (num_gpus_ > 0); }

  //! PLU factorization of an M x M matrix
  template<typename P>
  void getrf(int M, std::vector<P> &A, std::vector<int> &ipiv) const;
  //! PLU solve of an M x M matrix
  template<typename P>
  void getrs(int M, std::vector<P> const &A, std::vector<int> const &ipiv, std::vector<P> &b) const;

  #ifdef ASGARD_USE_GPU
  //! PLU factorization of an M x M matrix
  template<typename P>
  void getrf(int M, gpu::vector<P> &A, gpu::vector<int> &ipiv) const;
  //! PLU solve of an M x M matrix
  template<typename P>
  void getrs(int M, gpu::vector<P> const &A, gpu::vector<gpu::direct_int> const &ipiv, P b[]) const;
  //! PLU solve of an M x M matrix
  template<typename P>
  void getrs(int M, gpu::vector<P> const &A, gpu::vector<gpu::direct_int> const &ipiv,
             gpu::vector<P> &b) const
  {
    getrs<P>(M, A, ipiv, b.data());
  }
  //! PLU solve of an M x M matrix
  template<typename P>
  void getrs(int M, gpu::vector<P> const &A, gpu::vector<gpu::direct_int> const &ipiv,
             std::vector<P> &b) const {
    gpu::vector<P> gpu_b{b};
    getrs(M, A, ipiv, gpu_b);
    gpu_b.copy_to_host(b);
  }
  #endif

  //! tri-diagonal solver, factorization stage
  template<typename P>
  void pttrf(std::vector<P> &diag, std::vector<P> &subdiag) const;
  //! tri-diagonal solver, solve using the factors
  template<typename P>
  void pttrs(std::vector<P> const &diag, std::vector<P> const &subdiag, std::vector<P> &b) const;

  #ifdef ASGARD_USE_GPU
  //! set the active device
  void set_device(gpu::device device) const {
    #if ASGARD_MAX_NUM_GPUS > 1
    gpu::set_device(device.id);
    #else
    std::ignore = device;
    #endif
  }
  //! synchronize the device
  void device_synchronize() const { gpu::device_synchronize(); }
  //! fill the vector with zeros
  template<typename P>
  void fill_zeros(gpu::vector<P> &x) const { fill_zeros(x.size(), x.data()); }
  //! fill a gpu array with zeros
  template<typename P>
  void fill_zeros(int64_t num, P x[]) const { gpu::fill_zeros<P>(num, x); }
  //! fill a gpu array with zeros
  template<typename P>
  void fill_zeros(int64_t num, gpu::wrap_array<P> x) const { this->fill_zeros<P>(num, x()); }
  //! increment add, assuming contiguous gpu arrays
  template<typename P>
  void axpy(int num, no_deduce<P> alpha, P const x[], P y[]) const {
    blas_.axpy(num, alpha, x, y);
  }
  //! increment add using alpha = 1, assuming contiguous gpu arrays
  template<typename P>
  void axpy(int num, P const x[], P y[]) const {
    blas_.axpy(num, x, y);
  }
  //! increment add, assuming contiguous gpu arrays
  template<typename P>
  void axpy(int num, no_deduce<P> alpha,  gpu::wrap_array<P const> x, gpu::wrap_array<P> y) const {
    blas_.axpy(num, alpha, x(), y());
  }
  //! sale an array, assuming contiguous gpu arrays
  template<typename P>
  void scal(int num, no_deduce<P> alpha, P x[]) const {
    blas_.scal(num, alpha, x);
  }
  //! sale an array, assuming contiguous gpu arrays
  template<typename P>
  void scal(int num, no_deduce<P> alpha, gpu::wrap_array<P> x) const { scal(num, alpha, x()); }
  //! dot product between two vectors
  template<typename P>
  P dot(int num, P const x[], P const y[]) const {
    return blas_.dot(num, x, y);
  }
  //! dot product of a vector with itself
  template<typename P>
  P dot1(int num, P const x[]) const {
    P const n = blas_.nrm2(num, x);
    return n * n;
  }
  //! norm-2 of a vector
  template<typename P>
  P nrm2(int num, P const x[]) const {
    P const n = blas_.nrm2(num, x);
    return n;
  }
  //! dot product between two vectors, result in VRAM
  template<typename P>
  void dot_device(int num, P const x[], P const y[], P* result_dev) const {
    blas_.dot_device(num, x, y, result_dev);
  }
  //! dot product of a vector with itself, result in VRAM
  template<typename P>
  void dot1_device(int num, P const x[], P* result_dev) const {
    blas_.dot_device(num, x, x, result_dev);
  }
  //! norm-2 of a vector, result in VRAM
  template<typename P>
  void nrm2_device(int num, P const x[], P* result_dev) const {
    blas_.nrm2_device(num, x, result_dev);
  }
  //! transpose of a matrix, times a vector
  template<typename P>
  void gemtv(int m, int n, no_deduce<P> alpha, P const A[], P const x[],
             no_deduce<P> beta, P y[]) const {
    blas_.gemtv(m, n, alpha, A, x, beta, y);
  }
  //! matrix, times a vector
  template<typename P>
  void gemv(int m, int n, no_deduce<P> alpha, P const A[], P const x[],
             no_deduce<P> beta, P y[]) const {
    blas_.gemv(m, n, alpha, A, x, beta, y);
  }
  #endif

private:
  int num_gpus_ = 0;
  #ifdef ASGARD_USE_GPU
  gpu::blas_engine blas_;
  #endif
};

//! singleton, wrapper around some compute capabilities
inline std::optional<__signleton_compute_resources> compute;

} // namespace asgard

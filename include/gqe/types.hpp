/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <gqe/utility/helpers.hpp>

#include <boost/container/vector.hpp>
#include <cudf/types.hpp>
#include <rmm/cuda_device.hpp>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace gqe {

/// @brief Generic owning pointer used for non-typed external buffer lifetimes.
using owning_pointer = std::unique_ptr<void, std::function<void(void*)>>;

/**
 * @brief Byte allocator used by allocator-aware storage objects.
 *
 * @tparam Allocator Allocator supplied by the storage owner.
 */
template <class Allocator>
using storage_allocator_t =
  typename std::allocator_traits<Allocator>::template rebind_alloc<std::byte>;

/**
 * @brief Rebind a storage allocator to allocate objects of type @p T.
 *
 * @tparam Allocator Allocator supplied by the storage owner.
 * @tparam T Object type to allocate.
 */
template <class Allocator, class T>
using storage_rebind_allocator_t =
  typename std::allocator_traits<storage_allocator_t<Allocator>>::template rebind_alloc<T>;

/**
 * @brief Boost vector using the storage allocator rebound to @p T.
 *
 * @tparam Allocator Allocator supplied by the storage owner.
 * @tparam T Element type stored in the vector.
 */
template <class Allocator, class T>
using storage_vector_t = boost::container::vector<T, storage_rebind_allocator_t<Allocator, T>>;

/**
 * @brief Enum to specify which engine to use for I/O operations.
 */
enum class io_engine_type { automatic, io_uring, psync };

/**
 * @brief Enum to specify the type of a join.
 * check here for more details: https://substrait.io/relations/logical_relations/#join-types
 */
enum class join_type_type { inner, left, left_semi, left_anti, full, single };

/**
 * @brief Enum to specify policy for enabling the unique keys optimization for inner hash join.
 */
enum class unique_keys_policy : int {
  none,   ///< Disable the unique keys optimization.
  right,  ///< Build on right side, and assume keys are unique.
  left,   ///< Build on left side, and assume keys are unique.
  either  ///< Build on either left or right side, and assume keys are unique.
};

/**
 * @brief Enum indicating which side(s) of an inner equi-join have join keys that cover a primary or
 * unique key, making that side eligible as the perfect-hashing build side. Set by the
 * `join_perfect_hash` optimizer rule.
 */
enum class perfect_hash_policy : int {
  none,   ///< Neither side's join keys cover a PK/UK; perfect hashing is not eligible.
  right,  ///< The right side's join keys cover a PK/UK.
  left,   ///< The left side's join keys cover a PK/UK.
  either  ///< Both sides' join keys cover a PK/UK.
};

/**
 * @brief Representation of a set of CPUs.
 *
 * C++ wrapper class for the Linux `CPU_SET` type. It can also be used to represent other resource
 * types, such as NUMA node set.
 *
 * The CPU set is compatible with operating system interfaces such as `sched_setaffinity` and
 * `mbind`.
 */
class cpu_set {
 public:
  static constexpr int max_count = 1024; /**< Maximum CPU ID. Can be increased if required. */
  static constexpr unsigned int qword_count = utility::divide_round_up(
    max_count, sizeof(unsigned long) * CHAR_BIT); /**< Number of unsigned longs in the cpu_set. */
  static constexpr std::size_t byte_count =
    qword_count * sizeof(unsigned long); /**< Size of the cpu_set in bytes. */

  /**
   * @brief Create an empty CPU set.
   */
  explicit cpu_set();

  /**
   * @brief Destroy the CPU set.
   */
  ~cpu_set();

  /**
   * @brief Create a CPU set with CPU ID as a member.
   */
  explicit cpu_set(int cpu_id);

  /**
   * @brief Copy-construct from a `cpu_set_t`.
   */
  explicit cpu_set(const cpu_set_t& other, const int32_t num_cpus);

  /**
   * @brief Copy-construct from the other CPU set.
   */
  cpu_set(const cpu_set& other);

  /**
   * @brief Copy the other CPU set.
   */
  cpu_set& operator=(const cpu_set& other);

  /**
   * @brief Add a CPU ID to the set.
   */
  cpu_set& add(int cpu_id) noexcept;

  /**
   * @brief Zero the set.
   */
  cpu_set& zero() noexcept;

  /**
   * @brief Return whether CPU ID is a member of the set.
   */
  [[nodiscard]] bool contains(int cpu_id) const noexcept;

  /**
   * @brief Return the current number of CPUs in the set.
   */
  [[nodiscard]] int count() const noexcept;

  /**
   * @brief Return whether the set is empty.
   */
  [[nodiscard]] bool empty() const noexcept;

  /**
   * @brief Return the first (lowest) CPU ID in the set.
   *
   * @throws std::logic_error if the set is empty.
   */
  [[nodiscard]] int front() const;

  /**
   * @brief Return the last (highest) CPU ID in the set.
   *
   * @throws std::logic_error if the set is empty.
   */
  [[nodiscard]] int back() const;

  /**
   * @brief Return the IDs in the set in increasing order.
   */
  [[nodiscard]] std::vector<int> ids() const;

  /**
   * @brief Return the IDs in the set as a comma-separated list, such as "0,2,3".
   */
  [[nodiscard]] std::string to_list() const;

  /**
   * @brief Return the raw bits of the set.
   */
  [[nodiscard]] const unsigned long* bits() const noexcept;

  /**
   * @brief Return the raw bits of the set.
   */
  [[nodiscard]] unsigned long* bits() noexcept;

  /**
   * @brief Visualize the bits of the CPU set.
   *
   * This method is helpful for debugging.
   */
  [[nodiscard]] std::string pretty_print() const;

  /**
   * @brief Compare two CPU sets for equality.
   */
  bool operator==(const cpu_set& other) const noexcept;

 private:
  cpu_set_t* _cpu_set;
};

/**
 * @brief Context manager class for caching CPU mask and setting to full CPU mask.
 *
 * This is a linux-compatible thread guard that (1) caches the current CPU affinity mask,
 * (2) sets the affinity mask to all-CPUs, then (3) on destruction, restores the cached mask.
 *
 * Due to Linux thread inheritance semantics, threads inheret their parent's CPU mask.
 * nvCOMP, for example, creates threads for host compression. This limits their affinity to
 * the parent's thread affinity, which may be insufficient. This object allows us to
 * temporarily reset the thread affinity so the child task can utilize all threads.
 */
class scoped_cpu_affinity {
 public:
  /**
   * @brief Creates the affinity guard, caches the mask, and sets affinity to full mask.
   */
  scoped_cpu_affinity();
  /**
   * @brief Resets the CPU affinity mask to the cached mask, and destructs self.
   */
  ~scoped_cpu_affinity();
  scoped_cpu_affinity(const scoped_cpu_affinity&)            = delete;
  scoped_cpu_affinity& operator=(const scoped_cpu_affinity&) = delete;

  scoped_cpu_affinity(scoped_cpu_affinity&&) noexcept   = default;
  scoped_cpu_affinity& operator=(scoped_cpu_affinity&&) = default;

 private:
  cpu_set _prev_mask;
};

/**
 * The operating system page kind.
 *
 * Linux supports multiple page kinds. These include regular "small" pages, huge pages,
 * and transparent huge pages. Huge pages come in different sizes. For example, the x86_64
 * architecture supports 2 MB and 1 GB huge pages.
 *
 * == Transparent Huge Pages Configuration ==
 *
 * The recommended configuration for transparent huge pages are:
 * ```sh
 * sudo bash -c 'echo madvise > /sys/kernel/mm/transparent_hugepage/enabled'
 * sudo bash -c 'echo madvise > /sys/kernel/mm/transparent_hugepage/defrag'
 * ```
 * With these settings, GQE can control whether or not THP are enabled, and
 * memory allocations will fail if THP are requested but not available.
 *
 * In more detail, the default page kind is configured with
 * `/sys/kernel/mm/transparent_hugepage/enabled`. Valid settings are `never`, `madvise`, and
 * `always`. The setting `madvise` sets the default to small pages, the setting `always` to
 * transparent huge pages. These settings allow GQE to set a custom page size. In contrast, `never`
 * prevents GQE from configuring transparent huge pages.
 *
 * The transparent huge page reclamation behavior is configured with
 * `/sys/kernel/mm/transparent_hugepage/defrag`. Valid settings are `always`, `defer+madvise`,
 * `madvise`, `defer`, and `never`. The first three settings stall on the `madvise` syscall (i.e.,
 * allocation) until enough transparent huge pages are available. In contrast, `defer` and `never`
 * allow small pages to be allocated despite requesing transparent huge pages.
 *
 * == Huge Pages Configuration ==
 *
 * The system administrator must configure huge pages in the operating system before they can be
 * allocated by GQE. Linux supports reserving huge pages ahead-of-time or allocating huge pages
 * on-the-fly (i.e,. overcommit).
 *
 * The number of system-wide reserved and overcommitted 2 MB huge pages are set with:
 * ```
 * echo 20 > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages
 * echo 20 > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_overcommit_hugepages
 * ```
 *
 * The equivalent reservation setting for each NUMA node is:
 * ```
 * echo 20 > /sys/devices/system/node/node0/hugepages/hugepages-2048kB/nr_hugepages
 * ```
 *
 * Substitute the NUMA node and page size as necessary.
 *
 * == References ==
 *
 * More information on huge pages and transparent huge pages is available in the Linux kernel
 * documentation:
 * - https://www.kernel.org/doc/Documentation/vm/transhuge.txt
 * - https://www.kernel.org/doc/Documentation/vm/hugetlbpage.txt
 */
class page_kind {
 public:
  enum type {
    system_default, /**< The system default page size. Linux systems typically configure either
                      small pages or transparent huge pages. */
    small, /**< Forces the use of small pages. On x86_64 the page size is 4 KB. PPC64le supports 4
              KB and 64 KB. AARCH64 supports 4 KB, 16 KB, and 64 KB. A single page size is
              configured at boot time. */
    transparent_huge, /**< Forces the use of transparent huge pages, even if they are disabled in
                         the OS default page kind. */
    huge2mb,          /**< Allocate 2 MB huge pages with `mmap`. */
    huge1gb           /**< Allocate 1 GB huge pages with `mmap`. */
  };

  /**
   * Create a page kind of type system default.
   */
  page_kind();

  /**
   * Create a page kind of the specified type.
   */
  explicit page_kind(type type);

  /**
   * @brief Return the page kind type.
   */
  [[nodiscard]] type value() const noexcept;

  /**
   * @brief Return the page size of the type.
   */
  [[nodiscard]] std::size_t size() const noexcept;

 private:
  type _type{system_default};
};

namespace memory_kind {

/**
 * @brief System memory allocated with the default system allocator.
 */
struct system {
  bool operator==(system const& other) const;
};

/**
 * @brief System memory allocated on a specific NUMA node.
 *
 * The memory resource for numa is managed centrally by task_manager_context.
 * Use task_manager_context::get_memory_resource(memory_kind::numa{...}) to access it.
 */
struct numa {
  cpu_set numa_node_set;                                           /**< NUMA node set hint. */
  gqe::page_kind::type page_kind = gqe::page_kind::system_default; /**< Page kind hint */

  /**
   * @brief Construct numa with explicit numa_node_set.
   */
  numa(cpu_set node_set, gqe::page_kind::type pk = gqe::page_kind::system_default);

  /**
   * @brief Construct numa using the memory affinity of the current CUDA device.
   */
  explicit numa(gqe::page_kind::type pk = gqe::page_kind::system_default);

  bool operator==(numa const& other) const;
};

/**
 * @brief Pinned system memory allocated with `cudaMallocHost`.
 */
struct pinned {
  bool operator==(pinned const& other) const;
};

/**
 * @brief Pinned host memory allocated on a specific NUMA node with a specific page kind.
 *
 * The memory resource for numa_pinned is managed centrally by task_manager_context.
 * Use task_manager_context::get_memory_resource(memory_kind::numa_pinned{...}) to access it.
 */
struct numa_pinned {
  cpu_set numa_node_set;                                           /**< NUMA node set hint. */
  gqe::page_kind::type page_kind = gqe::page_kind::system_default; /**< Page kind hint */

  /**
   * @brief Construct numa_pinned with explicit numa_node_set.
   */
  numa_pinned(cpu_set node_set, gqe::page_kind::type pk = gqe::page_kind::system_default);

  /**
   * @brief Construct numa_pinned using the memory affinity of the current CUDA device.
   */
  explicit numa_pinned(gqe::page_kind::type pk = gqe::page_kind::system_default);

  bool operator==(numa_pinned const& other) const;
};
/**
 * @brief CUDA device memory.
 */
struct device {
  rmm::cuda_device_id device_id; /**< CUDA device identifier hint. */

  bool operator==(device const& other) const;
};

/**
 * @brief CUDA managed memory.
 */
struct managed {
  bool operator==(managed const& other) const;
};

/**
 * @brief Inter-process shared memory.
 *
 * The memory resource for shared_segment is managed centrally by task_manager_context.
 * Use task_manager_context::get_memory_resource(memory_kind::shared_segment{}) to access it.
 */
struct shared_segment {
  bool operator==(shared_segment const&) const;
};

/**
 * @brief NUMA pool memory.
 *
 * The memory resource for numa_pool is managed centrally by task_manager_context.
 * Use task_manager_context::get_memory_resource(memory_kind::numa_pool{}) to access it.
 *
 * @note Uses cudaMemPool for allocations.
 */
struct numa_pool {
  // cudaMemPool_t only supports specifying a single NUMA node id. Ref:
  // https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaMemLocation.html#structcudaMemLocation
  int numa_node_id; /**< NUMA node id. */

  /**
   * @brief Construct numa_pool with explicit numa node id.
   */
  numa_pool(int numa_node_id);

  /**
   * @brief Construct numa_pool using the memory affinity of the current CUDA device.
   */
  numa_pool();

  bool operator==(numa_pool const& other) const;
};

/**
 * @brief Shared NUMA pool memory.
 *
 * The memory resource for shared_numa_pool is managed centrally by
 * task_manager_context. Use
 * task_manager_context::get_memory_resource(memory_kind::shared_numa_pool{})
 * to access it.
 *
 * @note Uses shared_numa_pool_resource (cudaMemPool export/import capable).
 */
struct shared_numa_pool {
  // cudaMemPool_t only supports specifying a single NUMA node id. Ref:
  // https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaMemLocation.html#structcudaMemLocation
  int numa_node_id; /**< NUMA node id. */

  /**
   * @brief Construct shared_numa_pool with explicit numa node id.
   */
  shared_numa_pool(int numa_node_id);

  /**
   * @brief Construct shared_numa_pool using the memory affinity of the
   * current CUDA device.
   */
  shared_numa_pool();

  bool operator==(shared_numa_pool const& other) const;
};

/**
 * @brief Memory kind of an in-memory table.
 */
using type = std::variant<memory_kind::system,
                          memory_kind::numa,
                          memory_kind::pinned,
                          memory_kind::numa_pinned,
                          memory_kind::device,
                          memory_kind::managed,
                          memory_kind::shared_segment,
                          memory_kind::numa_pool,
                          memory_kind::shared_numa_pool>;

/**
 * @brief Return whether the GPU can directly access the memory kind
 */
bool is_gpu_accessible(memory_kind::type type);

/**
 * @brief Return whether the CPU can directly access the memory kind
 */
bool is_cpu_accessible(memory_kind::type type);

/**
 * @brief Hash function for memory_kind::type.
 */
struct type_hash {
  std::size_t operator()(memory_kind::type const& type) const;
};

}  // namespace memory_kind

namespace storage_kind {

/**
 * @copydoc gqe::memory_kind::system_memory
 */
using system_memory = memory_kind::system;

/**
 * @copydoc gqe::memory_kind::numa_memory
 */
using numa_memory = memory_kind::numa;

/**
 * @copydoc gqe::memory_kind::pinned_memory
 */
using pinned_memory = memory_kind::pinned;

/**
 * @copydoc gqe::memory_kind::device_memory
 */
using device_memory = memory_kind::device;

/**
 * @copydoc gqe::memory_kind::managed_memory
 */
using managed_memory = memory_kind::managed;

/**
 * @copydoc gqe::memory_kind::numa_pinned_memory
 */
using numa_pinned_memory = memory_kind::numa_pinned;

/**
 * @copydoc gqe::memory_kind::shared_segment
 */
using shared_segment_memory = memory_kind::shared_segment;

/**
 * @copydoc gqe::memory_kind::numa_pool
 */
using numa_pool_memory = memory_kind::numa_pool;

/**
 * @copydoc gqe::memory_kind::shared_numa_pool
 */
using shared_numa_pool_memory = memory_kind::shared_numa_pool;

/**
 * @brief Parquet file format, optionally Hive partitioned.
 */
struct parquet_file {
  std::vector<std::string> file_paths; /**< File paths. */
};

/**
 * @brief Storage kind of a table.
 *
 * The storage kind declares the physical representation of a table. For
 * example, the storage kind can be in-memory or a file. Some storage kinds also
 * take a location hint that specifies where the table should be stored, e.g.,
 * on which NUMA node.
 */
using type = std::variant<storage_kind::system_memory,
                          storage_kind::numa_memory,
                          storage_kind::pinned_memory,
                          storage_kind::device_memory,
                          storage_kind::managed_memory,
                          storage_kind::numa_pinned_memory,
                          storage_kind::shared_segment_memory,
                          storage_kind::numa_pool_memory,
                          storage_kind::shared_numa_pool_memory,
                          storage_kind::parquet_file>;

/**
 * @brief Return whether the storage kind reads the table's data from a file rather than memory.
 *
 * True for file-backed kinds (currently only @ref parquet_file), which are read from disk and carry
 * no in-memory row groups or compression statistics. False for every memory-backed kind.
 */
[[nodiscard]] bool is_file_backed(storage_kind::type type);

}  // namespace storage_kind

namespace partitioning_schema_kind {

/**
 * @brief Automatic partitioning that infers the schema from the data.
 *
 * Inferrence of the partitioning schema is only possible for files. In-memory
 * storage defaults to `none`.
 */
struct automatic {};

/**
 * @brief Do not partition data.
 */
struct none {};

/**
 * @brief Key-by partitioning schema.
 *
 * The data are partitioned by key. Each unique key defines a partition.
 */
struct key {
  std::vector<std::string> columns; /**< Declare the key attributes. */
};

/**
 * @brief Partitioning schema kind of a table.
 *
 * The partitioning schema kind declares how records are assigned to table
 * partitions.
 */
using type = std::variant<partitioning_schema_kind::automatic,
                          partitioning_schema_kind::none,
                          partitioning_schema_kind::key>;

};  // namespace partitioning_schema_kind

/**
 * @brief Indicate the algorithm used for compression.
 */
enum class compression_format : int8_t {
  none,        ///< Uncompressed
  ans,         ///< ANS compression
  lz4,         ///< LZ4 compression
  snappy,      ///< snappy compression
  gdeflate,    ///< GDeflate compression
  deflate,     ///< Deflate compression
  cascaded,    ///< Cascaded compression
  zstd,        ///< ZSTD compression
  gzip,        ///< GZIP compression
  bitcomp,     ///< Bitcomp compression
  bitpacking,  ///< Bitpacking-only Cascaded compression
};

/**
 * @brief Indicate which backend is used for nvCOMP decompress.
 */
enum class decompression_backend : int8_t {
  auto_,  ///< Let nvCOMP pick the backend (mapped to NVCOMP_DECOMPRESS_BACKEND_DEFAULT)
  sm,     ///< SM-based decompress backend
  de,     ///< DE decompress engine backend
};

/**
 * @brief Base compression statistics.
 *
 * This structure tracks compression metrics for a single contiguous buffer of data.
 * It does not contain nested structures and is used both for:
 * - Standard (non-string) columns directly
 * - Components of string columns (offsets and chars buffers)
 */
struct fixed_width_compression_statistics {
  size_t num_compressed_row_groups = 0;  /// Number of compressed row groups.
  int64_t compressed_size          = 0;  /// Stored size in bytes, whatever the formats.
  int64_t uncompressed_size        = 0;  /// Uncompressed size in bytes.

  fixed_width_compression_statistics& operator+=(const fixed_width_compression_statistics& other);
};

/**
 * @brief Compression statistics for string columns (offsets + chars breakdown).
 *
 * String columns consist of two separate buffers (offsets and chars), each with their own
 * compression statistics. This structure provides the detailed breakdown.
 */
struct string_compression_statistics {
  fixed_width_compression_statistics
    offsets_stats;  /// Compression statistics for the offsets buffer.
  fixed_width_compression_statistics chars_stats;  /// Compression statistics for the chars buffer.

  string_compression_statistics& operator+=(const string_compression_statistics& other);
};

/**
 * @brief Column compression statistics per column, which can be aggregated for multiple row groups.
 *
 * For standard (non-string) columns, use fixed_width_compression_statistics directly.
 * For string columns, use string_compression_statistics which provides offsets and chars breakdown.
 */
using column_compression_statistics =
  std::variant<fixed_width_compression_statistics, string_compression_statistics>;

/**
 * @brief Statistics of a column per row group. It could be aggregated for multiple row groups
 * within a single column.
 */
struct column_statistics {
  size_t column_id = 0;  /// Column ID.

  column_compression_statistics compression_stats;  /// Compression statistics of the column.
};

/// A buffer of a column that is compressed as one unit.
enum class column_part : int8_t {
  value,      ///< The values of a fixed-width column
  chars,      ///< The characters of a string column
  offsets,    ///< The offsets of a string column
  null_mask,  ///< The null mask of a column
};

/// The number of values of `column_part`.
inline constexpr std::size_t num_column_parts =
  static_cast<std::size_t>(column_part::null_mask) + 1;

/// One format a compression unit was compressed with. The uncompressed size is the unit's.
struct compression_candidate_statistics {
  compression_format format = compression_format::none;  ///< The format compressed with.
  /// The backend whose pass compressed it, `auto_` outside automatic selection.
  decompression_backend backend = decompression_backend::auto_;
  int64_t compressed_size       = 0;  ///< Bytes it compressed the unit to.
};

/**
 * @brief What was stored for one compression unit: one part of one column in one row group.
 *
 * @details A unit whose format a plan gave has no candidates, and neither has a unit of a table
 * restored from a snapshot.
 */
struct compression_unit_statistics {
  size_t column_id           = 0;                   ///< Position of the column in its table.
  column_part part           = column_part::value;  ///< The buffer of the column.
  size_t row_group           = 0;  ///< Position of the row group among those its write produced.
  cudf::type_id element_type = cudf::type_id::EMPTY;      ///< Type of the elements of the buffer.
  compression_format format  = compression_format::none;  ///< `none` when stored uncompressed.
  std::optional<decompression_backend> backend;           ///< Empty when stored uncompressed.
  int64_t uncompressed_size = 0;                          ///< Bytes of the buffer.
  int64_t compressed_size   = 0;  ///< Bytes stored, equal to `uncompressed_size` if uncompressed.
  /// Every format the unit was compressed with, including the stored one.
  std::vector<compression_candidate_statistics> candidates;
};

/**
 * @brief Statistics of a table.
 */
struct table_statistics {
  int64_t num_rows      = 0;  /// Number of rows in the table.
  size_t num_row_groups = 0;  /// Number of row groups in the table.
  size_t num_columns    = 0;  /// Number of columns in the table.

  std::vector<column_statistics> column_stats         = {};  /// Column statistics per column ID.
  std::vector<compression_unit_statistics> unit_stats = {};  /// One entry per compression unit.

  table_statistics() = default;

  /**
   * @brief Initialize the table statistics with the given number of rows and columns.
   *
   * The initialization is performed along with `table_statistics_manager`.
   * We don't initialize the num_row_groups here because we don't know the number of row groups
   * during construction. And row groups are atomically updated later via `append_table_statistics`.
   *
   * @param num_rows_ number of rows
   * @param column_types data types of the columns, used to determine whether a column is a string
   * column or not. We need this information because we need to initialize the appropriate
   * compression statistics for each column.
   */
  table_statistics(int64_t num_rows_, std::span<cudf::data_type const> column_types);

  /**
   * @brief Add the column statistics for a given column to the current table statistics.
   *
   * @param col_stats column statistics to append
   */
  void add_column_statistics(const column_statistics& col_stats);

  /**
   * @brief Append a table statistics to the current one.
   *
   * Accumulate the number of rows, number of row groups, compressed and uncompressed sizes in
   * bytes, and number of compressed row groups, and add the compression units.
   *
   * @param new_stats table statistics to append
   */
  void append_table_statistics(const table_statistics& new_stats);
};

class query_context;
class task_manager_context;
class context_reference;
class task;

/**
 * @brief Functor for generating tasks for user-defined relations.
 *
 * The first argument of the functor is a vector with the same length as the number of child
 * relations, where the `i`th element is a vector of tasks holding the output of the `i`th child
 * relation. These tasks serve as the input to the functor.
 *
 * The second argument is the context reference.
 *
 * The third argument is the task ID both as the input and as the output. When the functor
 * constructs a new task, it should use this argument as the task ID, and also increment this
 * argument.
 *
 * The fourth argument is the stage ID of the tasks generated by the functor.
 *
 * The return value of the functor is a vector of the output tasks.
 */
using user_defined_task_functor = std::function<std::vector<std::shared_ptr<task>>(
  std::vector<std::vector<std::shared_ptr<task>>>, context_reference ctx_ref, int32_t&, int32_t)>;

namespace window_frame_bound {

/**
 * @brief Windows which do not have finite bounds but instead extend to the end of the partition.
 */
struct unbounded {
  bool operator==(const unbounded& other) const { return true; }

  bool operator!=(const unbounded& other) const { return false; }
};

/**
 * @brief Windows which extend a finite number of rows before or after the current row.
 */
struct bounded {
  bounded(int64_t bound) : _bound(bound) {}

  [[nodiscard]] int64_t get_bound() const noexcept { return _bound; }

  bool operator==(const bounded& other) const { return _bound == other.get_bound(); }

  bool operator!=(const bounded& other) const { return _bound != other.get_bound(); }

 private:
  int64_t _bound;
};

using type = std::variant<unbounded, bounded>;

}  // namespace window_frame_bound

/**
 * @brief Indicate how DECIMAL values are represented.
 */
enum class decimal_type : int8_t {
  double_,  ///< Represent DECIMAL values as FLOAT64
  decimal,  ///< Represent DECIMAL values as cuDF fixed-point types
};

/**
 * @brief Select how a query's physical plan is converted to a task graph.
 *
 * Both paths use the legacy task-graph executor. The QEP path first lowers and normalizes the
 * physical plan as a QEP, then adapts the normalized QEP to a legacy task graph.
 */
enum class execution_backend_type : int8_t {
  legacy_task_graph,  ///< Build the legacy task graph directly from the physical plan.
  qep_task_graph,     ///< Lower and normalize a QEP, then adapt it to a legacy task graph.
};

/**
 * @brief Uniform to_string / from_string interface for optimization-parameter enum types.
 *
 * Any enum field in @c optimization_parameters with a corresponding overload pair is
 * automatically handled by the serialization layer without additional registration.
 */
std::string to_string(io_engine_type e) noexcept;
std::string to_string(compression_format e) noexcept;
std::string to_string(decompression_backend e) noexcept;
std::string to_string(decimal_type e) noexcept;
std::string to_string(execution_backend_type e) noexcept;
std::string to_string(column_part e) noexcept;

template <typename T>
T from_string(std::string_view s);

template <>
io_engine_type from_string<io_engine_type>(std::string_view s);

template <>
compression_format from_string<compression_format>(std::string_view s);

template <>
decompression_backend from_string<decompression_backend>(std::string_view s);

template <>
decimal_type from_string<decimal_type>(std::string_view s);

template <>
execution_backend_type from_string<execution_backend_type>(std::string_view s);

template <>
column_part from_string<column_part>(std::string_view s);

}  // namespace gqe

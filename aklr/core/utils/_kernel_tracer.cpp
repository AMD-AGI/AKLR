/***************************************************************************************************
 * SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
 **************************************************************************************************/

// Kernel dispatch timestamps of replayed graph dispatches, bound to the node and
// scope that captured them. A graph exec forms its kernel arguments at fixed
// addresses. Calibration identifies each node's addresses by toggling nodes and
// swallowing every kernel packet of the calibration launches.
// The tool times a kernel with a completion signal of its own on the packet, read
// through ROCr. A packet that follows one with a completion signal completes no
// sooner than about 4 us after it, however short its kernel, so rocprofiler-sdk's
// kernel dispatch tracing, which signals every packet, cannot time a shorter
// kernel. The tool signals only kernels captured in a scope, and never two
// neighbours on a queue in one replay: each is timed in some of the replays, and
// reported in the others at the mean of those, so a kernel has one record per
// replay.
// A signal the runtime itself puts on a packet stays, or, on a kernel the tool
// signals, moves to a barrier behind the kernel.
// The Python session adapter consumes these records directly, without Kineto.
#include <cxxabi.h>
#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/experimental/registration.h>
#include <rocprofiler-sdk/external_correlation.h>
#include <rocprofiler-sdk/intercept_table.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>
#include <rocprofiler-sdk/version.h>
// ROCr's tool table, the only holder of hsa_amd_queue_intercept_register; its
// includes resolve beside it only in this mode
#define AMD_INTERNAL_BUILD
#include <hsa/hsa_api_trace.h>
#undef AMD_INTERNAL_BUILD

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// shortcut: rebuilds in a tool what the HIP runtime and rocprofiler-sdk 1.3.5
// lack; retire it when they record each dispatch's graph node, as CUPTI does
// (ROCm/rocm-systems #14204 and #14211 infer it from dispatch order)
namespace aklr::kernel_tracer {
namespace {

// a timed kernel dispatch of the window's graph replays
struct Dispatch {
  uint64_t tag;           // the graph exec plan and node it replays
  uint64_t slot;          // its kernel argument address: one per packet of an exec
  uint64_t kernel_object; // names its kernel
  uint64_t nanoseconds;
  uint32_t grid;      // in work-items, along x
  uint32_t workgroup; // in work-items, along x
};

// the graph exec plan and node a dispatch replays, and the HIP call and scope
// that captured the node
struct Attribution {
  int64_t exec = -1;
  int64_t node = -1;
  uint64_t call = 0;
  uint64_t scope = 0;
};

// The completed window, with dispatch names and node ownership.
struct Profile {
  std::vector<Dispatch> dispatches;
  std::vector<Attribution> attribution;
  std::vector<std::string> kernels;
};

// a packet's tag: the plan and the node that dispatches it
constexpr int kNodeBits = 24;
constexpr int kTagBits = 48;
constexpr uint64_t kNodeMask = (1ull << kNodeBits) - 1;
constexpr uint64_t kPlanMask = (1ull << (kTagBits - kNodeBits)) - 1;
// the completion signals the tool makes before it waits, up to a second, for
// the oldest kernel to return one; it makes one more when that kernel does not
constexpr size_t kSignals = 1024;

// a node of a graph exec, and the HIP call and scope that made it: a capture's,
// or the call that added it by hand
struct Node {
  uint64_t call = 0;
  uint64_t scope = 0;
};

// what a graph exec dispatches: each kernel packet's kernel argument address,
// bound to its node by calibration
struct Plan {
  uint64_t serial = 0;
  std::vector<hipGraphNode_t> nodes; // the source graph's, top level
  std::vector<Node> info;
  std::unordered_map<hipGraphNode_t, size_t> index;
  std::vector<bool> enabled;     // as hipGraphNodeSetEnabled last left them
  std::vector<uint32_t> packets; // kernel packets per launch, per node
  std::unordered_map<uint64_t, uint32_t> slots; // kernel argument address ->
                                                // node
  std::string unattributable; // why its dispatches cannot be bound
};

struct Captured {
  hipGraphNode_t node;
  uint64_t call;
  uint64_t scope;
};

// a stream capture: the nodes each HIP call added to its graph
struct Capture {
  hipStream_t stream = nullptr;             // the stream that began it
  std::thread::id thread;                   // the thread that began it
  std::unordered_set<hipGraphNode_t> known; // the graph's nodes so far owned
  std::unordered_map<hipStream_t, std::vector<hipGraphNode_t>>
      leaves; // each capturing stream's dependencies, last seen
  std::vector<Captured> captured;
};

// runs work as its scope ends, however it ends
template <typename Work> struct AtExit {
  Work work;
  ~AtExit() { work(); }
};
template <typename Work> AtExit(Work) -> AtExit<Work>;

// marks a thread inside the tool for a callback's span
struct Entered {
  explicit Entered(bool &flag) : flag(flag) { flag = true; }
  ~Entered() { flag = false; }
  bool &flag;
};

// a kernel argument address of a planned exec: its plan and node, and whether a
// scope captured the node
struct Slot {
  uint64_t tag = 0;
  bool timed = false;
};

// a kernel packet of an exec: its plan and node, and its kernel argument
// address, which another exec may take once this one is destroyed
struct Key {
  uint64_t tag = 0;
  uint64_t slot = 0;
  bool operator==(const Key &other) const {
    return tag == other.tag && slot == other.slot;
  }
};

struct KeyHash {
  size_t operator()(const Key &key) const {
    return std::hash<uint64_t>()(key.tag * 0x9e3779b97f4a7c15ull ^ key.slot);
  }
};

// a kernel packet running with one of the tool's completion signals
struct Pending {
  hsa_signal_t signal;
  hsa_agent_t agent;
  Dispatch dispatch;
  uint64_t batch; // the batch that writes it
};

// the last kernel packet written to a queue
struct Last {
  bool signalled = false;
  Key key; // its tag 0 unless a scope captured its node
};

thread_local bool t_in_tool =
    false; // the tool's own HIP queries reach its HIP API callback too
thread_local bool t_in_hsa = false; // and its HSA calls its HSA API callback
thread_local bool t_calibrating = false; // the slots it reserves are swallowed
thread_local uint64_t t_batch = 0; // the batch the thread is rewriting
// the interceptor's per-thread buffer, never destroyed, as below
thread_local auto *t_rewritten =
    new std::vector<hsa_kernel_dispatch_packet_t>();

// a kernel dispatch packet's kernel argument address; nullopt for any other
// packet. AMD's extended dispatch packet lays it out as the standard one does
std::optional<uint64_t> kernarg_of(const hsa_kernel_dispatch_packet_t &packet) {
  const auto type = (packet.header >> HSA_PACKET_HEADER_TYPE) &
                    ((1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1);
  if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH ||
      (type == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
       reinterpret_cast<const hsa_amd_ext_kernel_dispatch_packet_t &>(packet)
               .amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH)) {
    return reinterpret_cast<uint64_t>(packet.kernarg_address);
  }
  return std::nullopt;
}

// the fields the tool reads and writes sit where the standard packet has them
static_assert(offsetof(hsa_amd_ext_kernel_dispatch_packet_t, kernarg_address) ==
              offsetof(hsa_kernel_dispatch_packet_t, kernarg_address));
static_assert(offsetof(hsa_amd_ext_kernel_dispatch_packet_t, kernel_object) ==
              offsetof(hsa_kernel_dispatch_packet_t, kernel_object));
static_assert(offsetof(hsa_amd_ext_kernel_dispatch_packet_t, workgroup_size_x) ==
              offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_x));
static_assert(offsetof(hsa_amd_ext_kernel_dispatch_packet_t, completion_signal) ==
              offsetof(hsa_kernel_dispatch_packet_t, completion_signal));

// a kernel dispatch packet's grid along x, in work-items; AMD's extended
// packet counts it in clusters of workgroups where the standard one has it
uint32_t grid_of(const hsa_kernel_dispatch_packet_t &packet) {
  const auto type = (packet.header >> HSA_PACKET_HEADER_TYPE) &
                    ((1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1);
  if (type != HSA_PACKET_TYPE_VENDOR_SPECIFIC)
    return packet.grid_size_x;
  const auto &extended =
      reinterpret_cast<const hsa_amd_ext_kernel_dispatch_packet_t &>(packet);
  return extended.cluster_count_x * extended.cluster_size_x *
         extended.workgroup_size_x;
}

class KernelTracer {
public:
  // reaches the process's one tool: rocprofiler_configure's callback carries
  // no pointer to it
  static KernelTracer &instance() {
    static auto *tracer = new KernelTracer();
    return *tracer;
  }

  static rocprofiler_tool_configure_result_t *
  tool(uint32_t, const char *, uint32_t, rocprofiler_client_id_t *id) {
    id->name = "aklr-kernel-tracer";
    rocprofiler_at_intercept_table_registration(
        &KernelTracer::on_hsa_table, ROCPROFILER_HSA_TABLE, &instance());
    static rocprofiler_tool_configure_result_t result{
        sizeof(rocprofiler_tool_configure_result_t), &KernelTracer::initialize,
        nullptr, &instance()};
    return &result;
  }

  // registers this tool with the rocprofiler-sdk torch links, as Kineto does.
  // rocprofiler-sdk 1.3.5 takes it only before the SDK configures, and ROCr
  // makes interceptable queues only once the SDK is loaded: before the
  // process's first kernel
  void attach() {
    // the registration exports these; a child inheriting them configures the
    // SDK as it starts, before it can register this tool
    std::vector<std::pair<const char *, std::optional<std::string>>> inherited;
    for (const char *name :
         {"ROCPROFILER_REGISTER_FORCE_LOAD", "ROCPROFILER_REGISTER_LIBRARY"}) {
      const char *value = std::getenv(name);
      inherited.emplace_back(name, value ? std::optional<std::string>(value)
                                         : std::nullopt);
    }
    const auto status = rocprofiler_force_configure(&KernelTracer::tool);
    for (const auto &[name, value] : inherited) {
      value ? setenv(name, value->c_str(), 1) : unsetenv(name);
    }
    if (status == ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED) {
      throw std::runtime_error(
          "aklr kernel tracer: rocprofiler-sdk configured before the tracer "
          "registered, and below 1.4.0 it takes no tool after that (import "
          "aklr.core.utils.testing before the process's first kernel and, "
          "with torch >= 2.12, before it initializes the GPU; start the "
          "process without ROCPROFILER_REGISTER_FORCE_LOAD and "
          "ROCPROFILER_REGISTER_LIBRARY)");
    }
    check(status, "register");
    if (hip_.handle == 0) {
      throw std::runtime_error(
          "aklr kernel tracer: rocprofiler-sdk did not configure the tool");
    }
  }

  // a window sees every HIP call and times the kernels its graph replays
  // dispatch from a scope; between windows the tool sees only code objects
  // load and queues come into use
  void start() {
    if (!intercept_register_ || !core_ || !ext_) {
      throw std::runtime_error("aklr kernel tracer: rocprofiler-sdk gave no "
                               "HSA table to intercept queues with");
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      launched_.clear();
      unattributable_.clear();
      // an exec or graph may have changed while the HIP calls went unseen
      plans_.clear();
      planned_.clear();
      captured_.clear();
    }
    {
      std::lock_guard<std::mutex> lock(fault_mutex_);
      fault_.clear();
    }
    {
      std::unique_lock<std::shared_mutex> lock(slots_mutex_);
      slots_.clear();
      planned_slots_ = 0;
    }
    {
      std::lock_guard<std::mutex> lock(signals_mutex_);
      // a failed window's: their kernels may still run, so they are not reused
      signals_ -= pending_.size();
      pending_.clear();
      window_.clear();
      seen_.clear();
      passes_.clear();
      last_.clear();
      yield_.clear();
    }
    check(rocprofiler_start_context(hip_), "start");
    timing_ = true;
  }

  // the HIP calls a thread makes between push and pop capture their graph nodes
  // into this scope
  void push(uint64_t scope) {
    check(rocprofiler_push_external_correlation_id(hip_, thread_id(),
                                                   {.value = scope}),
          "push a scope");
  }

  void pop() {
    rocprofiler_user_data_t scope{};
    check(rocprofiler_pop_external_correlation_id(hip_, thread_id(), &scope),
          "pop a scope");
  }

  void stop() {
    timing_ = false;
    check(rocprofiler_stop_context(hip_), "stop");
  }

  // The completed window, after stop().
  Profile profile() {
    std::vector<Dispatch> window;
    std::map<uint64_t, uint64_t> seen;
    std::unordered_map<Key, uint64_t, KeyHash> passes;
    {
      std::lock_guard<std::mutex> lock(fault_mutex_);
      if (!fault_.empty())
        throw std::runtime_error("the kernel tracer failed: " + fault_);
    }
    {
      std::lock_guard<std::mutex> lock(signals_mutex_);
      while (!pending_.empty()) {
        if (!completed(pending_.front().signal, true)) {
          throw std::runtime_error(
              "a kernel of the graph replays did not complete");
        }
        collect_front();
      }
      window.swap(window_);
      seen.swap(seen_);
      passes.swap(passes_);
    }
    fill_untimed(window, passes);
    std::lock_guard<std::mutex> lock(mutex_);
    Profile profile;
    profile.attribution = attribute(window, seen);
    for (const auto &dispatch : window) {
      auto name = names_.find(dispatch.kernel_object);
      profile.kernels.push_back(name == names_.end() ? "<unknown kernel>"
                                                     : demangle(name->second));
    }
    profile.dispatches = std::move(window);
    return profile;
  }

private:
  KernelTracer() = default;

  static void check(rocprofiler_status_t status, const char *what) {
    if (status != ROCPROFILER_STATUS_SUCCESS) {
      throw std::runtime_error(std::string("rocprofiler-sdk: ") + what + ": " +
                               rocprofiler_get_status_string(status));
    }
  }

  static rocprofiler_thread_id_t thread_id() {
    rocprofiler_thread_id_t id = 0;
    check(rocprofiler_get_thread_id(&id), "thread id");
    return id;
  }

  // a record at the kernel's mean time for each replay that did not time it
  static void
  fill_untimed(std::vector<Dispatch> &window,
               const std::unordered_map<Key, uint64_t, KeyHash> &passes) {
    struct Timed {
      size_t first = 0;
      uint64_t count = 0;
      uint64_t nanoseconds = 0;
    };
    std::unordered_map<Key, Timed, KeyHash> timed;
    for (size_t i = 0; i < window.size(); ++i) {
      auto &kernel = timed[{window[i].tag, window[i].slot}];
      if (kernel.count++ == 0)
        kernel.first = i;
      kernel.nanoseconds += window[i].nanoseconds;
    }
    for (const auto &[key, kernel] : timed) {
      auto replays = passes.find(key);
      if (replays == passes.end() || replays->second <= kernel.count)
        continue;
      Dispatch mean = window[kernel.first];
      mean.nanoseconds = (kernel.nanoseconds + kernel.count / 2) / kernel.count;
      window.insert(window.end(), replays->second - kernel.count, mean);
    }
  }

  // each timed dispatch's plan, node and capturing call, every replayed packet
  // of a planned exec bound and every one a scope captured timed; the caller
  // holds mutex_
  std::vector<Attribution>
  attribute(const std::vector<Dispatch> &window,
            std::map<uint64_t, uint64_t> &seen) const {
    if (!unattributable_.empty()) {
      throw std::runtime_error("cannot attribute the replays of a graph with " +
                               unattributable_);
    }
    {
      std::lock_guard<std::mutex> lock(fault_mutex_);
      if (!fault_.empty())
        throw std::runtime_error("the kernel tracer failed: " + fault_);
    }
    if (unrestored_) {
      throw std::runtime_error("calibration could not restore a graph node's "
                               "enabled state");
    }
    std::vector<Attribution> attribution(window.size());
    std::unordered_set<Key, KeyHash> timed;
    for (size_t i = 0; i < window.size(); ++i) {
      const uint64_t tag = window[i].tag;
      const uint64_t serial = tag >> kNodeBits, node = tag & kNodeMask;
      auto plan = planned_.find(serial);
      if (plan == planned_.end() || node >= plan->second->info.size()) {
        throw std::runtime_error(
            "a dispatch of the graph replays matched no graph node");
      }
      const auto &info = plan->second->info[node];
      if (!info.call) {
        throw std::runtime_error("a dispatch of the graph replays matched a "
                                 "node no traced HIP call captured");
      }
      attribution[i] = {static_cast<int64_t>(serial),
                        static_cast<int64_t>(node), info.call, info.scope};
      timed.insert({tag, window[i].slot});
    }
    for (const auto &[serial, expected] : launched_) {
      if (seen[serial] != expected) {
        throw std::runtime_error(std::to_string(seen[serial]) + " of " +
                                 std::to_string(expected) +
                                 " dispatches of the graph replays bound to "
                                 "their graph nodes");
      }
      auto plan = planned_.find(serial);
      if (plan == planned_.end())
        continue;
      for (const auto &[kernarg, node] : plan->second->slots) {
        if (plan->second->info[node].scope && plan->second->enabled[node] &&
            !timed.count({(serial << kNodeBits) | node, kernarg})) {
          throw std::runtime_error(
              "a kernel of the graph replays was never timed: neighbours on a "
              "queue are timed in different replays, so a graph of them needs "
              "at least two");
        }
      }
    }
    return attribution;
  }

  static std::string demangle(const std::string &name) {
    int status = 0;
    std::unique_ptr<char, decltype(&std::free)> demangled(
        abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status),
        &std::free);
    return status == 0 ? demangled.get() : name;
  }

  static void on_hsa_table(rocprofiler_intercept_table_t type, uint64_t,
                           uint64_t, void **tables, uint64_t count,
                           void *data) {
    if (type != ROCPROFILER_HSA_TABLE || count == 0)
      return;
    const auto *table = static_cast<const HsaApiTable *>(tables[0]);
    auto &tracer = *static_cast<KernelTracer *>(data);
    tracer.intercept_register_ =
        table->amd_ext_->hsa_amd_queue_intercept_register_fn;
    tracer.core_ = table->core_;
    tracer.ext_ = table->amd_ext_;
  }

  static int initialize(rocprofiler_client_finalize_t, void *tool_data) {
    auto &tracer = *static_cast<KernelTracer *>(tool_data);
    rocprofiler_tracing_operation_t symbol =
        ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER;
    // the calls that create a queue, reserve its slots or destroy it
    std::vector<rocprofiler_tracing_operation_t> core = {
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_create,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_destroy,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_scacq_screl,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_scacquire,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_relaxed,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_screlease,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_scacq_screl,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_scacquire,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_relaxed,
        ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_screlease};
    rocprofiler_tracing_operation_t amd_queue_create =
        ROCPROFILER_HSA_AMD_EXT_API_ID_hsa_amd_queue_create;
    // symbols_ and queues_ run from the attach on: rocprofiler-sdk reports a
    // code object loaded while it was stopped never again, and a queue must be
    // intercepted before a window's packets reach it
    if (rocprofiler_create_context(&tracer.symbols_) !=
            ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_create_context(&tracer.queues_) !=
            ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_create_context(&tracer.hip_) !=
            ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_configure_callback_tracing_service(
            tracer.symbols_, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, &symbol,
            1, &KernelTracer::on_symbol,
            &tracer) != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_configure_callback_tracing_service(
            tracer.queues_, ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API,
            core.data(), core.size(), &KernelTracer::on_queue,
            &tracer) != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_configure_callback_tracing_service(
            tracer.queues_, ROCPROFILER_CALLBACK_TRACING_HSA_AMD_EXT_API,
            &amd_queue_create, 1, &KernelTracer::on_queue,
            &tracer) != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_configure_callback_tracing_service(
            tracer.hip_, ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, nullptr,
            0, &KernelTracer::on_hip, &tracer) != ROCPROFILER_STATUS_SUCCESS ||
        // never started: rocprofiler-sdk has ROCr make interceptable queues
        // only for a tool that configures kernel dispatch tracing
        rocprofiler_create_context(&tracer.dispatches_) !=
            ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_create_buffer(
            tracer.dispatches_, 1 << 12, 1 << 11,
            ROCPROFILER_BUFFER_POLICY_LOSSLESS,
            [](rocprofiler_context_id_t, rocprofiler_buffer_id_t,
               rocprofiler_record_header_t **, size_t, void *, uint64_t) {},
            nullptr, &tracer.buffer_) != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_configure_buffer_tracing_service(
            tracer.dispatches_, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH,
            nullptr, 0, tracer.buffer_) != ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_start_context(tracer.symbols_) !=
            ROCPROFILER_STATUS_SUCCESS ||
        rocprofiler_start_context(tracer.queues_) !=
            ROCPROFILER_STATUS_SUCCESS) {
      return -1;
    }
    return 0;
  }

  static void on_symbol(rocprofiler_callback_tracing_record_t record,
                        rocprofiler_user_data_t *, void *data) {
    // the code object's own load comes here too, with another payload
    if (record.operation !=
            ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
        record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD) {
      return;
    }
    const auto *symbol = static_cast<
        const rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t
            *>(record.payload);
    if (!symbol->kernel_name)
      return;
    auto &tracer = *static_cast<KernelTracer *>(data);
    std::string_view name = symbol->kernel_name;
    if (name.size() > 3 && name.substr(name.size() - 3) == ".kd") {
      name.remove_suffix(3); // the kernel descriptor's, not the kernel's
    }
    std::lock_guard<std::mutex> lock(tracer.mutex_);
    tracer.names_[symbol->kernel_object] = std::string(name);
  }

  // shortcut: a queue in use before the attach is intercepted when a thread
  // next reserves its slots, racing another thread's doorbell on it (ROCr
  // registers interceptors unlocked); intercept every queue at its creation
  // once the tool loads before the runtime starts
  static void on_queue(rocprofiler_callback_tracing_record_t record,
                       rocprofiler_user_data_t *, void *data) {
    if (t_in_hsa)
      return;
    Entered entered(t_in_hsa);
    auto &tracer = *static_cast<KernelTracer *>(data);
    tracer.guarded([&] { tracer.queue_call(record); });
  }

  void queue_call(const rocprofiler_callback_tracing_record_t &record) {
    auto &tracer = *this;
    const auto *api =
        static_cast<const rocprofiler_callback_tracing_hsa_api_data_t *>(
            record.payload);
    const auto &args = api->args;
    const bool enter = record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER;
    if (record.kind == ROCPROFILER_CALLBACK_TRACING_HSA_AMD_EXT_API) {
      if (!enter && api->retval.hsa_status_t_retval == HSA_STATUS_SUCCESS) {
        const auto &create = args.hsa_amd_queue_create;
        for (uint32_t i = 0; i < create.num_descs; ++i) {
          if (create.descs[i].queue &&
              create.descs[i].engine_type == HSA_AMD_QUEUE_ENGINE_COMPUTE)
            tracer.intercept(create.descs[i].queue);
        }
      }
      return;
    }
    switch (record.operation) {
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_create:
      if (!enter && api->retval.hsa_status_t_retval == HSA_STATUS_SUCCESS)
        tracer.intercept(*args.hsa_queue_create.queue);
      break;
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_destroy:
      if (enter)
        tracer.forget(args.hsa_queue_destroy.queue);
      break;
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_scacq_screl:
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_scacquire:
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_relaxed:
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_add_write_index_screlease: {
      // the four take the same arguments
      const auto &add = args.hsa_queue_add_write_index_relaxed;
      if (enter) {
        tracer.intercept(add.queue);
      } else if (t_calibrating) {
        tracer.reserve(add.queue, api->retval.uint64_t_retval, add.value);
      }
      break;
    }
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_scacq_screl:
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_scacquire:
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_relaxed:
    case ROCPROFILER_HSA_CORE_API_ID_hsa_queue_cas_write_index_screlease: {
      const auto &cas = args.hsa_queue_cas_write_index_relaxed;
      if (enter) {
        tracer.intercept(cas.queue);
      } else if (t_calibrating && api->retval.uint64_t_retval == cas.expected &&
                 cas.value > cas.expected) {
        tracer.reserve(cas.queue, cas.expected, cas.value - cas.expected);
      }
      break;
    }
    default:
      break;
    }
  }

  void intercept(const hsa_queue_t *queue) {
    if (!queue || !intercept_register_)
      return;
    std::lock_guard<std::mutex> lock(queues_mutex_);
    if (!intercepted_.insert(queue).second)
      return;
    auto *q = const_cast<hsa_queue_t *>(queue);
    if (intercept_register_(q, &KernelTracer::on_packets, q) !=
        HSA_STATUS_SUCCESS) {
      unintercepted_ = true; // not a ROCr intercept queue
      return;
    }
    // ROCr stamps a signalled packet's start and end only on a profiled queue
    ext_->hsa_amd_profiling_set_profiler_enabled_fn(q, 1);
  }

  void forget(const hsa_queue_t *queue) {
    {
      std::lock_guard<std::mutex> lock(queues_mutex_);
      intercepted_.erase(queue);
    }
    // a queue made at its address starts with no packet before its first
    std::lock_guard<std::mutex> lock(signals_mutex_);
    last_.erase(queue);
  }

  void reserve(const hsa_queue_t *queue, uint64_t first, uint64_t count) {
    std::lock_guard<std::mutex> lock(calibration_mutex_);
    reserved_.emplace_back(queue, first, first + count);
  }

  // ROCr hands each batch of packets written to an intercepted queue here, on
  // the thread that rang its doorbell; the batch's slots begin at first
  static void on_packets(const void *data, uint64_t count, uint64_t first,
                         void *queue,
                         hsa_amd_queue_intercept_packet_writer writer) {
    auto &tracer = instance();
    const bool calibrating = tracer.calibrating_.load();
    if (!calibrating &&
        (!tracer.timing_.load() || tracer.planned_slots_.load() == 0)) {
      writer(data, count);
      return;
    }
    const auto *packets =
        static_cast<const hsa_kernel_dispatch_packet_t *>(data);
    t_rewritten->clear();
    t_batch = ++tracer.batches_;
    tracer.guarded([&] {
      tracer.read_batch(packets, count, first,
                        static_cast<hsa_queue_t *>(queue), calibrating);
    });
    auto &rewritten = *t_rewritten;
    // what it rewrote before a failure stands: those kernels are pending
    if (rewritten.empty()) {
      writer(data, count);
    } else {
      writer(rewritten.data(), rewritten.size());
    }
  }

  // a batch's kernel packets, rewritten into t_rewritten: the calibration's
  // own swallowed, a planned exec's counted and, when a scope captured its
  // node and its neighbour before carries no signal of the tool's, signalled
  void read_batch(const hsa_kernel_dispatch_packet_t *packets, uint64_t count,
                  uint64_t first, hsa_queue_t *queue, bool calibrating) {
    auto &tracer = *this;
    auto &rewritten = *t_rewritten;
    rewritten.clear();
    std::vector<std::pair<uint64_t, hsa_signal_t>> moved;
    // the runtime's signals taken off their kernels go behind them, also when
    // a later packet fails: the batch is written as far as it was rewritten,
    // and a stream waiting on a signal that went nowhere would wait for ever
    const auto settle = [&] {
      for (auto move = moved.rbegin(); move != moved.rend(); ++move) {
        hsa_kernel_dispatch_packet_t packet{};
        auto &barrier = reinterpret_cast<hsa_barrier_and_packet_t &>(packet);
        barrier.completion_signal = move->second;
        barrier.header = static_cast<uint16_t>(
            (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
            (1 << HSA_PACKET_HEADER_BARRIER));
        rewritten.insert(rewritten.begin() + move->first + 1, packet);
      }
      moved.clear();
    };
    try {
      for (uint64_t i = 0; i < count; ++i)
        read_packet(packets, count, first, i, queue, calibrating, moved);
    } catch (...) {
      settle();
      throw;
    }
    settle();
  }

  // one packet of a batch, as read_batch says; moved gets the runtime's
  // completion signal the tool's replaced, by the packet's index
  void read_packet(const hsa_kernel_dispatch_packet_t *packets, uint64_t count,
                   uint64_t first, uint64_t i, hsa_queue_t *queue,
                   bool calibrating,
                   std::vector<std::pair<uint64_t, hsa_signal_t>> &moved) {
    auto &tracer = *this;
    auto &rewritten = *t_rewritten;
    const auto kernarg = kernarg_of(packets[i]);
    if (!kernarg)
      return;
    if (calibrating && tracer.swallow(queue, first + i, *kernarg)) {
      if (rewritten.empty())
        rewritten.assign(packets, packets + count);
      // a barrier keeps the packet's fences, barrier bit and completion
      // signal, and runs nothing
      const uint16_t header = packets[i].header;
      const hsa_signal_t completion = packets[i].completion_signal;
      auto &barrier =
          reinterpret_cast<hsa_barrier_and_packet_t &>(rewritten[i]);
      barrier = hsa_barrier_and_packet_t{};
      barrier.completion_signal = completion;
      barrier.header = static_cast<uint16_t>(
          (header & ~((1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1)) |
          (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE));
      return;
    }
    if (!tracer.timing_.load())
      return;
    const Slot slot = tracer.slot(*kernarg);
    std::unique_lock<std::mutex> lock(signals_mutex_);
    const Last before = std::exchange(last_[queue], {});
    if (!slot.tag)
      return;
    ++seen_[slot.tag >> kNodeBits];
    if (!slot.timed)
      return;
    const Key key{slot.tag, *kernarg};
    ++passes_[key];
    last_[queue].key = key;
    // each of two neighbours is timed in the replays the other is not
    if (yield_.erase(key))
      return;
    if (before.signalled) {
      if (before.key.tag)
        yield_.insert(before.key);
      return;
    }
    hsa_agent_t agent{};
    if (ext_->hsa_amd_queue_get_info_fn(queue, HSA_AMD_QUEUE_INFO_AGENT,
                                        &agent) != HSA_STATUS_SUCCESS) {
      throw std::runtime_error("ROCr gave no agent for a queue");
    }
    const auto signal = acquire(lock);
    if (!signal)
      return;
    if (rewritten.empty())
      rewritten.assign(packets, packets + count);
    // the runtime's own signal, which a joining stream waits on, moves to a
    // barrier behind the kernel
    if (packets[i].completion_signal.handle != 0)
      moved.emplace_back(i, packets[i].completion_signal);
    rewritten[i].completion_signal = *signal;
    pending_.push_back(
        {*signal,
         agent,
         {slot.tag, *kernarg, packets[i].kernel_object, 0,
          grid_of(packets[i]), packets[i].workgroup_size_x},
         t_batch});
    // looked up again: acquire may have let the lock go
    last_[queue] = {true, key};
  }

  // a completion signal for a kernel packet, at 1: a free one, one a kernel
  // that completed returns, or a new one; nullopt when ROCr makes none. The
  // caller holds signals_mutex_ through lock
  std::optional<hsa_signal_t> acquire(std::unique_lock<std::mutex> &lock) {
    const auto collect = [&] {
      while (free_.empty() && !pending_.empty() &&
             completed(pending_.front().signal, false))
        collect_front();
    };
    collect();
    // past kSignals, wait for the oldest kernel unless this batch holds it: it
    // completes only once the batch is written. Another thread's batch may
    // hold it too, so the lock is let go for that thread to write it
    if (free_.empty() && signals_ >= kSignals && !pending_.empty() &&
        pending_.front().batch != t_batch) {
      const hsa_signal_t oldest = pending_.front().signal;
      lock.unlock();
      completed(oldest, true);
      lock.lock();
      collect();
    }
    if (!free_.empty()) {
      const hsa_signal_t signal = free_.back();
      free_.pop_back();
      return signal;
    }
    hsa_signal_t signal{};
    if (core_->hsa_signal_create_fn(1, 0, nullptr, &signal) !=
        HSA_STATUS_SUCCESS) {
      fault("ROCr made no completion signal to time a kernel with");
      return std::nullopt;
    }
    ++signals_;
    return signal;
  }

  // whether the kernel a signal went out with completed, waiting up to a
  // second when asked to
  bool completed(hsa_signal_t signal, bool wait) const {
    if (core_->hsa_signal_load_relaxed_fn(signal) < 1)
      return true;
    if (!wait)
      return false;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (std::chrono::steady_clock::now() < deadline) {
      if (core_->hsa_signal_load_relaxed_fn(signal) < 1)
        return true;
      std::this_thread::yield();
    }
    return false;
  }

  // reads the oldest pending kernel's time into the window and frees its
  // signal; the caller holds signals_mutex_
  void collect_front() {
    Pending pending = pending_.front();
    pending_.pop_front();
    hsa_amd_profiling_dispatch_time_t time{};
    const hsa_status_t status = ext_->hsa_amd_profiling_get_dispatch_time_fn(
        pending.agent, pending.signal, &time);
    // the signal is free again whatever its time reads
    core_->hsa_signal_store_relaxed_fn(pending.signal, 1);
    free_.push_back(pending.signal);
    if (status != HSA_STATUS_SUCCESS || time.end < time.start ||
        time.start == 0) {
      throw std::runtime_error("ROCr gave no time for a kernel of the graph "
                               "replays");
    }
    uint64_t frequency = 0; // of the system clock ROCr reports in
    if (core_->hsa_system_get_info_fn(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY,
                                      &frequency) != HSA_STATUS_SUCCESS ||
        frequency == 0) {
      throw std::runtime_error("ROCr gave no timestamp frequency");
    }
    pending.dispatch.nanoseconds = static_cast<uint64_t>(
        static_cast<double>(time.end - time.start) * 1e9 / frequency);
    window_.push_back(pending.dispatch);
  }

  // a kernel packet in a slot the calibrating thread reserved: one of the
  // calibration's own launch
  bool swallow(const hsa_queue_t *queue, uint64_t slot, uint64_t kernarg) {
    std::lock_guard<std::mutex> lock(calibration_mutex_);
    for (const auto &[reserved, begin, end] : reserved_) {
      if (reserved == queue && slot >= begin && slot < end) {
        swallowed_.insert(kernarg);
        return true;
      }
    }
    return false;
  }

  Slot slot(uint64_t kernarg) const {
    std::shared_lock<std::shared_mutex> lock(slots_mutex_);
    auto slot = slots_.find(kernarg);
    return slot == slots_.end() ? Slot{} : slot->second;
  }

  static void on_hip(rocprofiler_callback_tracing_record_t record,
                     rocprofiler_user_data_t *, void *data) {
    if (t_in_tool)
      return;
    Entered entered(t_in_tool);
    auto &tracer = *static_cast<KernelTracer *>(data);
    tracer.guarded([&] { tracer.hip_call(record); });
  }

  void hip_call(const rocprofiler_callback_tracing_record_t &record) {
    auto &tracer = *this;
    const auto *api =
        static_cast<const rocprofiler_callback_tracing_hip_api_data_t *>(
            record.payload);
    const auto &args = api->args;
    const bool ok = api->retval.hipError_t_retval == hipSuccess;
    if (record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER) {
      // the runtime frees an exec's kernel arguments with it
      if (record.operation ==
          ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecDestroy)
        tracer.unplan(args.hipGraphExecDestroy.graphExec);
      return;
    }
    switch (record.operation) {
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipStreamDestroy:
      if (ok) {
        std::lock_guard<std::mutex> lock(captures_mutex_);
        for (auto &[graph, capture] : captures_)
          capture.leaves.erase(args.hipStreamDestroy.stream);
      }
      // Querying a destroyed stream would overwrite the caller's HIP last error.
      return;
    // a replay owes its nodes' packets once it is launched; one that failed
    // dispatched none
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphLaunch:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphLaunch_spt:
      if (ok)
        tracer.launch(args.hipGraphLaunch.graphExec);
      break;
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipStreamBeginCapture:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipStreamBeginCapture_spt:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipStreamBeginCaptureToGraph:
      // the stream is the first argument of all three
      if (ok)
        tracer.begin_capture(args.hipStreamBeginCapture.stream);
      break;
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipStreamEndCapture:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipStreamEndCapture_spt:
      tracer.end_capture(args.hipStreamEndCapture.stream,
                         ok && args.hipStreamEndCapture.pGraph
                             ? *args.hipStreamEndCapture.pGraph
                             : nullptr);
      break;
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphInstantiate:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphInstantiateWithFlags:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphInstantiateWithParams:
      // the exec and the graph are the first two arguments of all three
      if (ok && args.hipGraphInstantiate.pGraphExec &&
          *args.hipGraphInstantiate.pGraphExec) {
        tracer.plan(*args.hipGraphInstantiate.pGraphExec,
                    args.hipGraphInstantiate.graph);
      }
      break;
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphDestroy:
      if (ok) {
        std::lock_guard<std::mutex> lock(tracer.mutex_);
        tracer.captured_.erase(args.hipGraphDestroy.graph);
      }
      break;
    // a node added by hand is its call's; a node destroyed leaves its address
    // to another
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipDrvGraphAddMemFreeNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipDrvGraphAddMemcpyNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipDrvGraphAddMemsetNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddBatchMemOpNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddChildGraphNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddEmptyNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddEventRecordNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddEventWaitNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddExternalSemaphoresSignalNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddExternalSemaphoresWaitNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddHostNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddKernelNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemAllocNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemFreeNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemcpyNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemcpyNode1D:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemcpyNodeFromSymbol:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemcpyNodeToSymbol:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddMemsetNode:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphAddNode:
      // the new node and its graph are the first two arguments of each
      if (ok && args.hipGraphAddKernelNode.pGraphNode)
        tracer.own(*args.hipGraphAddKernelNode.pGraphNode,
                   args.hipGraphAddKernelNode.graph, record.correlation_id);
      break;
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphDestroyNode:
      if (ok)
        tracer.disown(args.hipGraphDestroyNode.node);
      break;
    // an exec updated from another graph runs that graph's nodes, which no
    // capture of the exec's own graph owns
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecUpdate:
      if (ok)
        tracer.refuse(args.hipGraphExecUpdate.hGraphExec,
                      "an exec updated from another graph");
      break;
    // a changed node may dispatch from other kernel arguments, or by DMA
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecKernelNodeSetParams:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecChildGraphNodeSetParams:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecNodeSetParams:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecMemcpyNodeSetParams:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecMemcpyNodeSetParams1D:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecMemcpyNodeSetParamsFromSymbol:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecMemcpyNodeSetParamsToSymbol:
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphExecMemsetNodeSetParams:
      if (ok) // a failed change leaves the exec as it was
        // the exec is the first argument of each
        tracer.refuse(args.hipGraphExecDestroy.graphExec,
                      "an exec whose node was changed after instantiation");
      break;
    case ROCPROFILER_HIP_RUNTIME_API_ID_hipGraphNodeSetEnabled:
      if (ok) {
        tracer.enable(args.hipGraphNodeSetEnabled.hGraphExec,
                      args.hipGraphNodeSetEnabled.hNode,
                      args.hipGraphNodeSetEnabled.isEnabled != 0);
      }
      break;
    default:
      break;
    }
    // the nodes a call adds to a capture are the call's, in its caller's scope
    if (tracer.capturing_.load())
      tracer.mark(stream_of(record), record.correlation_id);
  }

  // runs a callback's work: an exception escaping into the runtime would end
  // the process, so it fails the window instead
  template <typename Work> void guarded(Work &&work) noexcept {
    try {
      work();
    } catch (const std::exception &error) {
      fault(error.what());
    } catch (...) {
      fault("an unknown error");
    }
  }

  void fault(const char *what) noexcept {
    try {
      std::lock_guard<std::mutex> lock(fault_mutex_);
      if (fault_.empty())
        fault_ = what;
    } catch (...) {
      unrestored_ = true; // nothing else left to tell it with
    }
  }

  // Kineto leaves these out of its traces: frequent, and no GPU work
  // the hipStream_t argument of a HIP call, if it has one
  static std::optional<hipStream_t>
  stream_of(const rocprofiler_callback_tracing_record_t &record) {
    // its offset in the call's arguments, found once per operation: iterating
    // stringifies them
    thread_local auto *kept_offsets =
        new std::unordered_map<rocprofiler_tracing_operation_t,
                               std::ptrdiff_t>();
    auto &offsets = *kept_offsets;
    const auto *api =
        static_cast<const rocprofiler_callback_tracing_hip_api_data_t *>(
            record.payload);
    auto offset = offsets.find(record.operation);
    if (offset == offsets.end()) {
      // the iteration hands out copies of the arguments, laid out as the call's
      // arguments, the first at 0
      std::pair<const char *, std::ptrdiff_t> found{nullptr, -1};
      rocprofiler_iterate_callback_tracing_kind_operation_args(
          record,
          [](rocprofiler_callback_tracing_kind_t,
             rocprofiler_tracing_operation_t, uint32_t number,
             const void *const address, int32_t indirection, const char *type,
             const char *, const char *, int32_t, void *data) {
            auto &[first, at] =
                *static_cast<std::pair<const char *, std::ptrdiff_t> *>(data);
            if (number == 0)
              first = static_cast<const char *>(address);
            auto distance =
                first ? static_cast<const char *>(address) - first : -1;
            if (at < 0 && indirection == 1 &&
                std::string_view(type).find("ihipStream_t") !=
                    std::string_view::npos &&
                distance >= 0 &&
                distance + sizeof(hipStream_t) <=
                    sizeof(rocprofiler_hip_api_args_t)) {
              at = distance;
            }
            return 0;
          },
          0, &found);
      offset = offsets.emplace(record.operation, found.second).first;
    }
    if (offset->second < 0)
      return std::nullopt;
    hipStream_t stream;
    std::memcpy(&stream,
                reinterpret_cast<const char *>(&api->args) + offset->second,
                sizeof(stream));
    return stream;
  }

  // shortcut: in a capture several threads feed at once, a node whose call has
  // not returned yet goes to the first call after it that reaches it; mark at
  // node creation once the runtime reports it
  // a call owns the nodes its capturing stream's dependencies gained, and
  // every node behind them not yet owned: a call's nodes depend on its
  // stream's earlier ones, or on nodes other calls own. A call whose arguments
  // show no stream, as a launch that carries it in a struct, is matched
  // against every stream the captures its thread began have reached
  void mark(std::optional<hipStream_t> stream,
            const rocprofiler_correlation_id_t &call) {
    std::lock_guard<std::mutex> lock(captures_mutex_);
    if (stream) {
      mark_stream(*stream, call);
      return;
    }
    std::vector<hipStream_t> streams;
    for (const auto &[graph, capture] : captures_) {
      if (capture.thread != std::this_thread::get_id())
        continue;
      for (const auto &[reached, leaves] : capture.leaves) {
        if (std::find(streams.begin(), streams.end(), reached) == streams.end())
          streams.push_back(reached);
      }
    }
    for (auto reached : streams)
      mark_stream(reached, call);
  }

  // the caller holds captures_mutex_
  void mark_stream(hipStream_t stream,
                   const rocprofiler_correlation_id_t &call) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    hipGraph_t graph = nullptr;
    const hipGraphNode_t *deps = nullptr;
    size_t n_deps = 0;
    if (hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &deps,
                                   &n_deps) != hipSuccess ||
        status != hipStreamCaptureStatusActive) {
      return;
    }
    auto capture = captures_.find(graph);
    if (capture == captures_.end())
      return; // begun before the window
    std::vector<hipGraphNode_t> leaves(deps, deps + n_deps);
    auto &last = capture->second.leaves[stream];
    if (leaves == last)
      return;
    auto &known = capture->second.known;
    std::vector<hipGraphNode_t> behind;
    for (auto leaf : leaves) {
      if (!known.count(leaf))
        behind.push_back(leaf);
    }
    while (!behind.empty()) {
      auto node = behind.back();
      behind.pop_back();
      if (!known.insert(node).second)
        continue;
      capture->second.captured.push_back(
          {node, call.internal, call.external.value});
      size_t count = 0;
      if (hipGraphNodeGetDependencies(node, nullptr, &count) != hipSuccess)
        continue;
      std::vector<hipGraphNode_t> parents(count);
      if (count && hipGraphNodeGetDependencies(node, parents.data(), &count) ==
                       hipSuccess) {
        for (size_t p = 0; p < count; ++p) {
          if (!known.count(parents[p]))
            behind.push_back(parents[p]);
        }
      }
    }
    last = std::move(leaves);
  }

  // a replay of a planned exec owes each enabled node's packets once; an exec
  // instantiated unseen has no nodes to bind its packets to
  void launch(hipGraphExec_t exec) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = plans_.find(exec);
    if (found == plans_.end()) {
      unattributable_ = "an exec instantiated outside the profiling window";
      return;
    }
    const Plan &plan = *found->second;
    if (!plan.unattributable.empty()) {
      unattributable_ = plan.unattributable;
      return;
    }
    uint64_t expected = 0;
    for (size_t i = 0; i < plan.packets.size(); ++i)
      expected += plan.enabled[i] ? plan.packets[i] : 0;
    launched_[plan.serial] += expected;
  }

  void enable(hipGraphExec_t exec, hipGraphNode_t node, bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = plans_.find(exec);
    if (found == plans_.end())
      return;
    auto index = found->second->index.find(node);
    if (index != found->second->index.end())
      found->second->enabled[index->second] = enabled;
  }

  // a graph's nodes in the order they were added
  static std::vector<hipGraphNode_t> graph_nodes(hipGraph_t graph) {
    size_t count = 0;
    if (!graph || hipGraphGetNodes(graph, nullptr, &count) != hipSuccess)
      return {};
    std::vector<hipGraphNode_t> nodes(count);
    if (count && hipGraphGetNodes(graph, nodes.data(), &count) != hipSuccess)
      return {};
    nodes.resize(count);
    return nodes;
  }

  void begin_capture(hipStream_t stream) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    hipGraph_t graph = nullptr;
    if (hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr,
                                   nullptr) != hipSuccess ||
        status != hipStreamCaptureStatusActive) {
      return;
    }
    // a graph captured into keeps the nodes it had before unowned
    auto before = graph_nodes(graph);
    std::lock_guard<std::mutex> lock(captures_mutex_);
    // a stream captured again, or a capture that ended unseen, leaves a stale
    // one
    for (auto c = captures_.begin(); c != captures_.end();) {
      c = c->second.stream == stream ? captures_.erase(c) : std::next(c);
    }
    auto &capture = captures_[graph];
    capture = Capture{};
    capture.stream = stream;
    capture.thread = std::this_thread::get_id();
    capture.leaves[stream]; // its dependencies, none yet seen
    capture.known.insert(before.begin(), before.end());
    capturing_ = true;
  }

  // a node a call added by hand is the call's
  void own(hipGraphNode_t node, hipGraph_t graph,
           const rocprofiler_correlation_id_t &call) {
    const Captured owned{node, call.internal, call.external.value};
    {
      std::lock_guard<std::mutex> lock(captures_mutex_);
      auto capture = captures_.find(graph);
      if (capture != captures_.end()) {
        if (capture->second.known.insert(node).second)
          capture->second.captured.push_back(owned);
        return;
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    captured_[graph].push_back(owned);
  }

  // a destroyed node's address may come back as another node
  void disown(hipGraphNode_t node) {
    {
      std::lock_guard<std::mutex> lock(captures_mutex_);
      for (auto &[graph, capture] : captures_) {
        capture.known.erase(node);
        auto &c = capture.captured;
        c.erase(std::remove_if(
                    c.begin(), c.end(),
                    [node](const Captured &x) { return x.node == node; }),
                c.end());
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &[graph, captured] : captured_) {
      captured.erase(
          std::remove_if(captured.begin(), captured.end(),
                         [node](const Captured &x) { return x.node == node; }),
          captured.end());
    }
  }

  // the nodes of the graph each call owns; any the capture made that no
  // traced call owns has no call
  void end_capture(hipStream_t stream, hipGraph_t graph) {
    Capture capture;
    {
      std::lock_guard<std::mutex> lock(captures_mutex_);
      auto found = std::find_if(
          captures_.begin(), captures_.end(),
          [stream](const auto &c) { return c.second.stream == stream; });
      if (found == captures_.end())
        return;
      capture = std::move(found->second);
      captures_.erase(found);
      capturing_ = !captures_.empty();
    }
    if (!graph)
      return;
    for (auto node : graph_nodes(graph)) {
      if (!capture.known.count(node))
        capture.captured.push_back({node, 0, 0});
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto &owned = captured_[graph]; // a capture into a graph adds to it
    owned.insert(owned.end(), capture.captured.begin(), capture.captured.end());
  }

  // memory of the current device, which the runtime copies and fills with
  // kernels, never by DMA
  static bool on_this_device(const void *ptr) {
    hipPointerAttribute_t attributes{};
    int device = -1;
    if (hipPointerGetAttributes(&attributes, ptr) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    return hipGetDevice(&device) == hipSuccess &&
           attributes.type == hipMemoryTypeDevice &&
           attributes.device == device;
  }

  // why the graph cannot be calibrated: a node the runtime dispatches anew
  // each launch, may run without a kernel, or that calibration cannot
  // disable; empty if none
  static std::string unattributable(hipGraph_t graph) {
    for (auto node : graph_nodes(graph)) {
      hipGraphNodeType type = hipGraphNodeTypeEmpty;
      if (hipGraphNodeGetType(node, &type) != hipSuccess)
        return "a node of unknown type";
      switch (type) {
      case hipGraphNodeTypeEmpty:
        break;
      case hipGraphNodeTypeKernel: {
        hipKernelNodeAttrValue value{};
        if (hipGraphKernelNodeGetAttribute(
                node, hipKernelNodeAttributeCooperative, &value) != hipSuccess)
          return "a kernel node of unknown launch";
        if (value.cooperative)
          return "a cooperative kernel node, which the runtime dispatches "
                 "anew each launch";
        break;
      }
      case hipGraphNodeTypeMemset: {
        hipMemsetParams params{};
        if (hipGraphMemsetNodeGetParams(node, &params) != hipSuccess ||
            !on_this_device(params.dst))
          return "a memset node of memory off this device";
        break;
      }
      case hipGraphNodeTypeMemcpy: {
        hipMemcpy3DParms params{};
        if (hipGraphMemcpyNodeGetParams(node, &params) != hipSuccess ||
            params.srcArray || params.dstArray ||
            !on_this_device(params.srcPtr.ptr) ||
            !on_this_device(params.dstPtr.ptr))
          return "a memcpy node with an end off this device's memory, which "
                 "the runtime may copy by DMA";
        // the runtime forms a kernel for a copy at instantiation only for a 1D
        // copy, unpitched, or one of kind DeviceToDevice; NoCU asks for DMA
        if (params.kind == hipMemcpyDeviceToDeviceNoCU ||
            ((params.srcPtr.pitch || params.dstPtr.pitch) &&
             params.kind != hipMemcpyDeviceToDevice))
          return "a memcpy node of a kind the runtime may copy by DMA or "
                 "dispatch anew each launch";
        break;
      }
      case hipGraphNodeTypeGraph:
        return "a child graph node, whose nodes cannot be disabled";
      default:
        return "a node of type " + std::to_string(type) +
               ", whose launch acts beyond kernels";
      }
    }
    return {};
  }

  std::shared_ptr<Plan> new_plan() {
    auto plan = std::make_shared<Plan>();
    std::lock_guard<std::mutex> lock(mutex_);
    plan->serial = next_plan_;
    next_plan_ = next_plan_ % kPlanMask + 1;
    return plan;
  }

  // at instantiation: the exec's nodes, each with the call that captured it,
  // and its kernel packets bound to them
  void plan(hipGraphExec_t exec, hipGraph_t graph) {
    auto plan = new_plan();
    plan->nodes = graph_nodes(graph);
    bool unowned = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      std::unordered_map<hipGraphNode_t, const Captured *> captured;
      if (auto found = captured_.find(graph); found != captured_.end()) {
        for (const auto &c : found->second)
          captured.emplace(c.node, &c);
      }
      for (size_t i = 0; i < plan->nodes.size(); ++i) {
        auto c = captured.find(plan->nodes[i]);
        unowned = unowned || c == captured.end();
        plan->info.push_back(c == captured.end()
                                 ? Node{}
                                 : Node{c->second->call, c->second->scope});
        plan->index.emplace(plan->nodes[i], i);
      }
    }
    plan->unattributable = plan->nodes.size() > kNodeMask
                               ? "more than 2^24 nodes"
                               : unattributable(graph);
    // a graph cloned, or made before the window, has nodes of unknown scope
    if (plan->unattributable.empty() && unowned)
      plan->unattributable = "a node no capture or HIP call in the profiling "
                             "window made";
    if (plan->unattributable.empty())
      calibrate(*plan, exec);
    install(exec, std::move(plan));
  }

  // after a planned exec changes: its packets bound to no node
  void refuse(hipGraphExec_t exec, const char *why) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!plans_.count(exec))
        return;
    }
    auto plan = new_plan();
    plan->unattributable = why;
    install(exec, std::move(plan));
  }

  void install(hipGraphExec_t exec, std::shared_ptr<Plan> plan) {
    unplan(exec);
    {
      std::unique_lock<std::shared_mutex> lock(slots_mutex_);
      for (const auto &[kernarg, node] : plan->slots)
        slots_[kernarg] = {(plan->serial << kNodeBits) | node,
                           node < plan->info.size() &&
                               plan->info[node].scope != 0};
      planned_slots_ = slots_.size();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    planned_[plan->serial] = plan;
    plans_[exec] = std::move(plan);
  }

  void unplan(hipGraphExec_t exec) {
    std::shared_ptr<Plan> plan;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto found = plans_.find(exec);
      if (found == plans_.end())
        return;
      plan = std::move(found->second);
      plans_.erase(found);
    }
    std::unique_lock<std::shared_mutex> lock(slots_mutex_);
    for (const auto &[kernarg, node] : plan->slots) {
      auto slot = slots_.find(kernarg);
      if (slot != slots_.end() &&
          slot->second.tag >> kNodeBits == plan->serial)
        slots_.erase(slot);
    }
    planned_slots_ = slots_.size();
  }

  // launches the exec once, every kernel packet of the launch swallowed; the
  // packets' kernel arguments
  std::optional<std::unordered_set<uint64_t>>
  calibration_launch(hipGraphExec_t exec, hipStream_t stream) {
    calibrating_ = true;
    t_calibrating = true;
    const bool launched = hipGraphLaunch(exec, stream) == hipSuccess &&
                          hipStreamSynchronize(stream) == hipSuccess;
    t_calibrating = false;
    calibrating_ = false;
    std::lock_guard<std::mutex> lock(calibration_mutex_);
    reserved_.clear();
    auto swallowed = std::exchange(swallowed_, {});
    if (!launched)
      return std::nullopt;
    return swallowed;
  }

  // binds each kernel packet's kernel arguments to its node. The first
  // launch disables every node and swallows nothing: it runs none of the
  // program's work, only what the runtime does at an exec's first launch, as
  // initializing the device heap. Then each kernel, memcpy and memset node is
  // disabled through its own run [l, r) of the launches that follow, every
  // kernel packet of which is swallowed, so the launches that miss a packet
  // name its node. A node toggles twice: the runtime refilters every packet
  // of its segment at each
  void calibrate(Plan &plan, hipGraphExec_t exec) {
    std::lock_guard<std::mutex> serial(calibrate_mutex_);
    {
      std::lock_guard<std::mutex> lock(queues_mutex_);
      if (unintercepted_) {
        plan.unattributable =
            "queues rocprofiler-sdk does not intercept (import "
            "aklr.core.utils.testing before the process's first kernel)";
        return;
      }
    }
    int device = 0;
    hipStream_t stream = nullptr;
    if (hipGetDevice(&device) != hipSuccess ||
        !(stream = calibration_stream(device))) {
      plan.unattributable = "no stream to calibrate it on";
      return;
    }
    const size_t n = plan.nodes.size();
    plan.enabled.assign(n, true);
    plan.packets.assign(n, 0);
    std::vector<unsigned> state(n, 1);
    std::vector<size_t> toggled;
    for (size_t i = 0; i < n; ++i) {
      hipGraphNodeType type = hipGraphNodeTypeEmpty;
      (void)hipGraphNodeGetType(plan.nodes[i], &type);
      if (type != hipGraphNodeTypeKernel && type != hipGraphNodeTypeMemcpy &&
          type != hipGraphNodeTypeMemset)
        continue;
      if (hipGraphNodeGetEnabled(exec, plan.nodes[i], &state[i]) !=
          hipSuccess) {
        plan.unattributable = "a node whose enabled state cannot be read";
        return;
      }
      plan.enabled[i] = state[i] != 0;
      toggled.push_back(i);
    }
    auto set = [&](size_t i, unsigned enabled) {
      if (state[i] == enabled)
        return true;
      state[i] = enabled;
      return hipGraphNodeSetEnabled(exec, plan.nodes[i], enabled) == hipSuccess;
    };
    // the program's nodes come back as they were, whatever ends calibration
    AtExit restore{[&] {
      for (size_t i : toggled) {
        if (!set(i, plan.enabled[i] ? 1 : 0))
          unrestored_ = true;
      }
    }};

    // the launches: enough runs [l, r) short of all of them for every node
    size_t launches = 1;
    while (launches * (launches + 1) / 2 - 1 < toggled.size())
      ++launches;
    std::map<std::pair<size_t, size_t>, size_t> owner; // run -> node
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t l = 0; l < launches && runs.size() < toggled.size(); ++l) {
      for (size_t r = l + 1; r <= launches && runs.size() < toggled.size();
           ++r) {
        if (l == 0 && r == launches)
          continue; // a node every launch misses names no kernel arguments
        owner[{l, r}] = toggled[runs.size()];
        runs.emplace_back(l, r);
      }
    }
    bool ran = true;
    for (size_t i : toggled)
      ran = ran && set(i, 0);
    ran = ran && hipGraphLaunch(exec, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess;
    std::vector<std::unordered_set<uint64_t>> seen;
    for (size_t t = 0; t < launches && ran; ++t) {
      for (size_t k = 0; k < runs.size() && ran; ++k)
        ran = set(toggled[k], t < runs[k].first || t >= runs[k].second);
      auto launched = ran ? calibration_launch(exec, stream) : std::nullopt;
      ran = launched.has_value();
      if (ran)
        seen.push_back(std::move(*launched));
    }
    if (!ran) {
      plan.unattributable = "a launch calibration could not run";
      return;
    }
    std::unordered_set<uint64_t> all;
    for (const auto &launch : seen)
      all.insert(launch.begin(), launch.end());
    for (uint64_t kernarg : all) {
      // the launches that miss it, which must be one run of them
      std::vector<bool> missed(launches);
      for (size_t t = 0; t < launches; ++t)
        missed[t] = !seen[t].count(kernarg);
      const size_t l =
          std::find(missed.begin(), missed.end(), true) - missed.begin();
      const size_t r =
          std::find(missed.begin() + l, missed.end(), false) - missed.begin();
      const bool run =
          std::find(missed.begin() + r, missed.end(), true) == missed.end();
      auto found = owner.find({l, r});
      if (kernarg == 0) {
        plan.unattributable = "a kernel packet with no kernel arguments";
      } else if (l == launches) {
        plan.unattributable = "kernel packets no node accounts for";
      } else if (!run || found == owner.end()) {
        plan.unattributable =
            "kernel packets whose arguments move between launches";
      }
      if (!plan.unattributable.empty()) {
        plan.slots.clear();
        return;
      }
      plan.slots[kernarg] = static_cast<uint32_t>(found->second);
      ++plan.packets[found->second];
    }
    // a node with no kernel ran by DMA or anew, beyond binding
    for (size_t i : toggled) {
      if (!plan.packets[i]) {
        plan.unattributable = "a node that dispatches no kernel packet";
        plan.slots.clear();
        return;
      }
    }
  }

  // a stream of the tool's own on the device, so calibration waits on no
  // stream of the program's
  hipStream_t calibration_stream(int device) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (auto found = streams_.find(device); found != streams_.end())
        return found->second;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
      return nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    streams_[device] = stream;
    return stream;
  }

  rocprofiler_context_id_t symbols_{0};
  rocprofiler_context_id_t queues_{0};
  rocprofiler_context_id_t hip_{0};
  rocprofiler_context_id_t dispatches_{0};
  rocprofiler_buffer_id_t buffer_{0};
  decltype(AmdExtTable::hsa_amd_queue_intercept_register_fn)
      intercept_register_ = nullptr;
  const CoreApiTable *core_ = nullptr; // ROCr's, as rocprofiler-sdk hands them
  const AmdExtTable *ext_ = nullptr;
  std::mutex mutex_;
  std::unordered_map<uint64_t, std::string>
      names_; // kernel object -> kernel name
  std::unordered_map<hipGraph_t, std::vector<Captured>> captured_;
  std::mutex captures_mutex_;
  std::unordered_map<hipGraph_t, Capture> captures_; // the captures under way
  std::atomic<bool> capturing_{false};
  std::unordered_map<hipGraphExec_t, std::shared_ptr<Plan>> plans_;
  std::unordered_map<uint64_t, std::shared_ptr<const Plan>>
      planned_; // the window's plans, by serial
  std::map<uint64_t, uint64_t>
      launched_;               // plan -> the dispatches its replays owe
  std::string unattributable_; // why a replayed exec cannot be bound
  std::unordered_map<int, hipStream_t> streams_;
  uint64_t next_plan_ = 1;
  std::atomic<bool> timing_{false}; // inside a window
  // the window's signalled kernels: those still running, oldest first, and
  // those read
  std::mutex signals_mutex_;
  std::deque<Pending> pending_;
  std::vector<Dispatch> window_;
  std::vector<hsa_signal_t> free_; // the tool's signals no kernel runs with
  size_t signals_ = 0;             // the tool's signals in use or free
  std::atomic<uint64_t> batches_{0}; // the batches rewritten so far
  std::map<uint64_t, uint64_t> seen_; // plan -> its kernel packets written
  // kernel packet -> the times it was written
  std::unordered_map<Key, uint64_t, KeyHash> passes_;
  std::unordered_map<const hsa_queue_t *, Last> last_;
  // kernel packets to leave unsignalled once
  std::unordered_set<Key, KeyHash> yield_;
  std::atomic<bool> unrestored_{false}; // sticky: the program's graph changed
  mutable std::mutex fault_mutex_;
  std::string fault_; // the window's first error inside a callback
  // kernel argument address -> plan and node, read by every intercepted batch
  mutable std::shared_mutex slots_mutex_;
  std::unordered_map<uint64_t, Slot> slots_;
  std::atomic<size_t> planned_slots_{0};
  std::mutex queues_mutex_;
  std::unordered_set<const hsa_queue_t *> intercepted_;
  bool unintercepted_ = false;
  // one calibration at a time; the slots its thread reserves, and the kernel
  // arguments of the packets swallowed from them
  std::mutex calibrate_mutex_;
  std::mutex calibration_mutex_;
  std::atomic<bool> calibrating_{false};
  std::vector<std::tuple<const hsa_queue_t *, uint64_t, uint64_t>> reserved_;
  std::unordered_set<uint64_t> swallowed_;
};

} // namespace

// Only tests inject a failure. Real callback/attribution errors propagate from stop().
std::string &next_failure = *new std::string();

} // namespace aklr::kernel_tracer

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // SDK 1.4.2 fixes queue interposition deadlocks (ROCM-29087), not node attribution.
#if ROCPROFILER_SDK_VERSION < 10402
  // below 1.4.2 the default queue interposition deadlocks a HIP graph whose
  // streams fork and join; read when the tool registers below
  setenv("ROCPROFILER_QUEUE_INTERPOSITION", "0",
         1); // the legacy queue intercept does not
#endif
  m.attr("rocprofiler_sdk_version") = pybind11::make_tuple(
      ROCPROFILER_SDK_VERSION_MAJOR, ROCPROFILER_SDK_VERSION_MINOR,
      ROCPROFILER_SDK_VERSION_PATCH);
  m.attr("hip_version") = pybind11::make_tuple(
      HIP_VERSION_MAJOR, HIP_VERSION_MINOR, HIP_VERSION_PATCH);
  using namespace aklr::kernel_tracer;
  KernelTracer::instance().attach();
  m.def("start", [] {
    KernelTracer::instance().start();
  });
  m.def("stop", [] {
    auto &tracer = KernelTracer::instance();
    tracer.stop();
    auto profile = tracer.profile();
    if (!next_failure.empty())
      throw std::runtime_error(std::exchange(next_failure, {}));
    pybind11::list records;
    for (size_t i = 0; i < profile.dispatches.size(); ++i) {
      const auto &d = profile.dispatches[i];
      const auto &a = profile.attribution[i];
      records.append(pybind11::make_tuple(
          a.scope, profile.kernels[i], d.nanoseconds, a.exec, a.node,
          d.workgroup ? d.grid / d.workgroup : 0));
    }
    return records;
  });
  m.def("push_scope", [](uint64_t id) { KernelTracer::instance().push(id); });
  m.def("pop_scope", [] { KernelTracer::instance().pop(); });
  m.def("fail_next_window", [](std::string error) {
    next_failure = std::move(error);
  });
}

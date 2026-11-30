CC ?= cc
.DEFAULT_GOAL := all
PYTHON ?= python3
NVCC ?= nvcc
BUILD ?= build
# The library's version, from the one version source (VERSION).
VERSION := $(shell cat VERSION)
# The flags the build needs are appended with `override`, so that CFLAGS or CPPFLAGS given on the command line
# (make CFLAGS=-O1) or in the environment replace only the optional part (the default -O2 -g) and keep them.
override CPPFLAGS += -Iinclude -Isrc -DLIBSIRCL_CPU_ONLY -DNCCL_OS_LINUX -DLIBSIRCL_VERSION='"$(VERSION)"'
CFLAGS ?= -O2 -g
# Diagnostic messages are bounded copies that truncate by design.
override CFLAGS += -std=c11 -fPIC -Wall -Wextra -Werror -Wno-format-truncation -pthread -MMD -MP
# Hardening, whatever the compiler's own defaults: stack protector and fortified libc calls (which need an
# optimized build, -O1 or above), full RELRO with immediate binding and a non-executable stack for the library.
override CFLAGS += -fstack-protector-strong
override CPPFLAGS += -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
HARDENING_LDFLAGS = -Wl,-z,relro,-z,now,-z,noexecstack

# The library: API layer, bootstrap, session engine, CUDA
# driver loader and the embedded kernel packs, plus SIRCL's native proxy and
# SIRCL's point-to-point native library, each twice: over the real libibverbs
# (loaded at run time) and over the shared-memory verbs stand-in (emulation).
ENGINE_SOURCES = src/engine.c src/engine_env.c src/engine_topo.c src/engine_mem.c \
                 src/engine_collectives.c src/engine_p2p.c src/engine_receipt.c
SOURCES = src/api.c src/bootstrap.c src/stubs.c src/aliases.c src/device_api.c $(ENGINE_SOURCES) \
          src/cuda_api.c src/kernelpack.c
TRANSPORT_HW = src/transport/proxy_hw.c src/transport/p2p_hw.c src/transport/verbs_dl.c
TRANSPORT_EMU = src/transport/proxy_emu.c src/transport/p2p_emu.c src/transport/shm_verbs.c
OBJECTS = $(SOURCES:src/%.c=$(BUILD)/%.o) $(TRANSPORT_HW:src/transport/%.c=$(BUILD)/transport/%.o) \
          $(TRANSPORT_EMU:src/transport/%.c=$(BUILD)/transport/%.o) $(BUILD)/kernels_fatbin.o $(BUILD)/fold_fatbin.o \
          $(BUILD)/links_fatbin.o $(BUILD)/p2p_fatbin.o
-include $(OBJECTS:.o=.d)

# Four kernel packs, CUDA C++ compiled ahead of time for GB10 (sm_121) and
# the workstation's RTX 5090 (sm_120): the transport pack (all-reduce,
# all-gather, reduce-scatter and all-to-all over the ring session), the fold
# pack (the local rank-ordered reduction of every other datatype and op), the
# link pack (the chain all-reduce and the link collectives) and the
# point-to-point pack (the channel send and receive kernels). nvcc (NVCC, CUDA
# 13.3 or later for sm_121) builds each fatbin from its sources into
# $(BUILD)/packs/ as part of the library's build; `make kernels` builds the
# four alone. The library embeds them and reports their SHA-256 in its setup
# agreement and receipts.
PACK_DIR = $(BUILD)/packs
KERNEL_HEADERS = $(wildcard kernels/*.cuh)
KERNEL_SOURCES = kernels/sircl_kernels.cu
FATBIN = $(PACK_DIR)/sircl_kernels.fatbin
FOLD_SOURCES = kernels/sircl_fold.cu
FOLD_FATBIN = $(PACK_DIR)/sircl_fold.fatbin
LINKS_SOURCES = kernels/sircl_links.cu
LINKS_FATBIN = $(PACK_DIR)/sircl_links.fatbin
P2P_SOURCES = kernels/sircl_p2p.cu
P2P_FATBIN = $(PACK_DIR)/sircl_p2p.fatbin
EP_SOURCES = kernels/sircl_ep.cu
EP_FATBIN = $(PACK_DIR)/sircl_ep.fatbin
PACKS = $(FATBIN) $(FOLD_FATBIN) $(LINKS_FATBIN) $(P2P_FATBIN) $(EP_FATBIN)
EP_C_SOURCES = src/ep.c src/ep_pack.c
EP_OBJECTS = $(EP_C_SOURCES:src/%.c=$(BUILD)/%.o) $(BUILD)/cuda_api.o $(BUILD)/ep_fatbin.o
-include $(EP_C_SOURCES:src/%.c=$(BUILD)/%.d)
# SIRCL's point-to-point native library is vendored byte-identical (src/transport/sircl_p2p_proxy.c, SHA-256
# in its .sha256 file); the build refuses a copy of other contents. P2P_FEATURES=1 (the default) compiles the
# engine's setup check of the library's local feature word (p2p_local_features bit 0: p2p_destroy counts
# failed verbs calls), which needs a copy that defines it (SIRCL change LF); the build refuses a copy without
# it. P2P_FEATURES=0 builds without the check.
P2P_PROXY = src/transport/sircl_p2p_proxy.c
P2P_FEATURES ?= 1
ifeq ($(P2P_FEATURES),1)
override CPPFLAGS += -DSCCL_P2P_LOCAL_FEATURES
endif
# AOT SASS for sm_120 (RTX 5090) and sm_121 (DGX Spark GB10), plus compute_120 PTX fallback so newer
# Blackwell/post-Blackwell GPUs JIT cleanly instead of failing with CUDA_ERROR_NO_BINARY_FOR_GPU.
NVCCFLAGS = -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_121,code=sm_121 -gencode arch=compute_120,code=compute_120
# The architectures the packs hold (the code= values), which a pack-load error names.
comma := ,
PACK_ARCHITECTURES = $(patsubst code=%,%,$(filter code=%,$(subst $(comma), ,$(NVCCFLAGS))))
$(BUILD)/kernelpack.o $(BUILD)/ep_pack.o: override CPPFLAGS += -DSCCL_PACK_ARCHITECTURES='"$(PACK_ARCHITECTURES)"'

.PHONY: all check clean generate kernels emulation-tools mpi-shim
all: $(BUILD)/libsircl.so $(BUILD)/libsircl_ep.so

$(BUILD) $(BUILD)/transport:
	mkdir -p $@
$(BUILD)/%.o: src/%.c include/nccl.h src/internal.h Makefile | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
# SIRCL's native proxy is vendored byte-identical as well (src/transport/sircl_roce_proxy.c, SHA-256 in its
# .sha256 file); the build refuses a copy of other contents. The engine checks its local feature word
# (roce_local_features) at setup. Both vendored copies carry LF line endings, the bytes SIRCL's release
# builds its natives from; a copy with carriage returns is refused even when its .sha256 was recorded.
ROCE_PROXY = src/transport/sircl_roce_proxy.c
$(BUILD)/roce_source.ok: $(ROCE_PROXY) $(ROCE_PROXY).sha256 | $(BUILD)
	test "$$(sha256sum $(ROCE_PROXY) | cut -d' ' -f1)" = "$$(cat $(ROCE_PROXY).sha256)" || \
	  { echo "$(ROCE_PROXY) differs from the vendored SIRCL source recorded in $(ROCE_PROXY).sha256"; exit 1; }
	! grep -q "$$(printf '\r')" $(ROCE_PROXY) || \
	  { echo "$(ROCE_PROXY) has CRLF line endings; vendor the LF bytes of SIRCL's oneshot/_roce_proxy.c"; exit 1; }
	grep -q 'roce_local_features' $(ROCE_PROXY) || \
	  { echo "$(ROCE_PROXY) predates SIRCL change LF (no roce_local_features); vendor SIRCL's oneshot/_roce_proxy.c with LF"; exit 1; }
	touch $@
$(BUILD)/transport/proxy_hw.o: src/transport/proxy_hw.c src/transport/sircl_roce_proxy.c $(BUILD)/roce_source.ok | $(BUILD)/transport
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/transport/verbs_dl.o: src/transport/verbs_dl.c | $(BUILD)/transport
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/transport/proxy_emu.o: src/transport/proxy_emu.c src/transport/sircl_roce_proxy.c $(BUILD)/roce_source.ok | $(BUILD)/transport
	$(CC) -Isrc/transport/fake_verbs $(CFLAGS) -c $< -o $@
# A stamp named for the P2P_FEATURES value, so changing it rebuilds the engine and repeats the source check.
$(BUILD)/p2p_features-%.stamp: | $(BUILD)
	rm -f $(BUILD)/p2p_features-*.stamp
	touch $@
$(ENGINE_SOURCES:src/%.c=$(BUILD)/%.o): $(BUILD)/p2p_features-$(P2P_FEATURES).stamp
$(BUILD)/p2p_source.ok: $(P2P_PROXY) $(P2P_PROXY).sha256 $(BUILD)/p2p_features-$(P2P_FEATURES).stamp | $(BUILD)
	test "$$(sha256sum $(P2P_PROXY) | cut -d' ' -f1)" = "$$(cat $(P2P_PROXY).sha256)" || \
	  { echo "$(P2P_PROXY) differs from the vendored SIRCL source recorded in $(P2P_PROXY).sha256"; exit 1; }
	! grep -q "$$(printf '\r')" $(P2P_PROXY) || \
	  { echo "$(P2P_PROXY) has CRLF line endings; vendor the LF bytes of SIRCL's p2p/_p2p_proxy.c"; exit 1; }
	if [ "$(P2P_FEATURES)" = 1 ] && ! grep -q 'p2p_local_features' $(P2P_PROXY); then \
	  echo "P2P_FEATURES=1: $(P2P_PROXY) predates SIRCL change LF (no p2p_local_features); vendor SIRCL's"; \
	  echo "p2p/_p2p_proxy.c with LF, or build with P2P_FEATURES=0"; exit 1; fi
	touch $@
$(BUILD)/transport/p2p_hw.o: src/transport/p2p_hw.c src/transport/p2p_names.h $(BUILD)/p2p_source.ok | $(BUILD)/transport
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/transport/p2p_emu.o: src/transport/p2p_emu.c src/transport/p2p_names.h $(BUILD)/p2p_source.ok | $(BUILD)/transport
	$(CC) -Isrc/transport/fake_verbs $(CFLAGS) -c $< -o $@
$(BUILD)/transport/shm_verbs.o: src/transport/shm_verbs.c | $(BUILD)/transport
	$(CC) -Isrc/transport/fake_verbs -Isrc/transport $(CFLAGS) -c $< -o $@
# The kernel packs. A missing or failing nvcc stops the build here, naming NVCC.
$(PACK_DIR):
	mkdir -p $@
$(FATBIN): $(KERNEL_SOURCES) $(KERNEL_HEADERS) | $(PACK_DIR)
	$(NVCC) $(NVCCFLAGS) -fatbin -o $@ $(KERNEL_SOURCES) || \
	  { echo "building $@ needs nvcc (NVCC=$(NVCC); CUDA 13.3 or later)"; exit 1; }
$(FOLD_FATBIN): $(FOLD_SOURCES) $(KERNEL_HEADERS) | $(PACK_DIR)
	$(NVCC) $(NVCCFLAGS) -fatbin -o $@ $(FOLD_SOURCES) || \
	  { echo "building $@ needs nvcc (NVCC=$(NVCC); CUDA 13.3 or later)"; exit 1; }
$(LINKS_FATBIN): $(LINKS_SOURCES) $(KERNEL_HEADERS) | $(PACK_DIR)
	$(NVCC) $(NVCCFLAGS) -fatbin -o $@ $(LINKS_SOURCES) || \
	  { echo "building $@ needs nvcc (NVCC=$(NVCC); CUDA 13.3 or later)"; exit 1; }
$(P2P_FATBIN): $(P2P_SOURCES) $(KERNEL_HEADERS) | $(PACK_DIR)
	$(NVCC) $(NVCCFLAGS) -fatbin -o $@ $(P2P_SOURCES) || \
	  { echo "building $@ needs nvcc (NVCC=$(NVCC); CUDA 13.3 or later)"; exit 1; }
$(EP_FATBIN): $(EP_SOURCES) $(KERNEL_HEADERS) | $(PACK_DIR)
	$(NVCC) $(NVCCFLAGS) -fatbin -o $@ $(EP_SOURCES) || \
	  { echo "building $@ needs nvcc (NVCC=$(NVCC); CUDA 13.3 or later)"; exit 1; }
kernels: $(PACKS)
$(BUILD)/kernels_fatbin.c: $(FATBIN) tools/embed_fatbin.py | $(BUILD)
	$(PYTHON) tools/embed_fatbin.py $(FATBIN) $@
$(BUILD)/fold_fatbin.c: $(FOLD_FATBIN) tools/embed_fatbin.py | $(BUILD)
	$(PYTHON) tools/embed_fatbin.py $(FOLD_FATBIN) $@ --symbol sccl_fold_fatbin
$(BUILD)/links_fatbin.c: $(LINKS_FATBIN) tools/embed_fatbin.py | $(BUILD)
	$(PYTHON) tools/embed_fatbin.py $(LINKS_FATBIN) $@ --symbol sccl_links_fatbin
$(BUILD)/p2p_fatbin.c: $(P2P_FATBIN) tools/embed_fatbin.py | $(BUILD)
	$(PYTHON) tools/embed_fatbin.py $(P2P_FATBIN) $@ --symbol sccl_p2p_fatbin
$(BUILD)/ep_fatbin.c: $(EP_FATBIN) tools/embed_fatbin.py | $(BUILD)
	$(PYTHON) tools/embed_fatbin.py $(EP_FATBIN) $@ --symbol sccl_ep_fatbin
$(BUILD)/kernels_fatbin.o $(BUILD)/fold_fatbin.o $(BUILD)/links_fatbin.o $(BUILD)/p2p_fatbin.o $(BUILD)/ep_fatbin.o: $(BUILD)/%.o: $(BUILD)/%.c
	$(CC) -fPIC -O0 -c $< -o $@
# The file is libsircl.so.<version>; its SONAME is the interface name libnccl.so.2, which the dynamic linker
# and ctypes.CDLL("libnccl.so.2") resolve. libsircl.so is a development link to it.
$(BUILD)/libsircl.so: $(BUILD)/libsircl.so.$(VERSION)
	ln -sf libsircl.so.$(VERSION) $@
# The Makefile is a prerequisite of the objects and the library, so a change of their flags rebuilds them.
$(filter $(BUILD)/transport/%.o,$(OBJECTS)): Makefile
$(BUILD)/libsircl.so.$(VERSION): $(OBJECTS) exports.map $(BUILD)/entries.ok Makefile
	$(CC) -shared -pthread $(LDFLAGS) $(HARDENING_LDFLAGS) -Wl,-soname,libnccl.so.2 -Wl,-Bsymbolic-functions -Wl,--version-script=exports.map -o $@ $(OBJECTS) -ldl
# Companion SIRCL-EP shared library: strictly isolated from libnccl.so.2, resolving the
# generic sirclP2pChannelExec bridge dynamically (no DT_NEEDED libnccl.so.2 edge that could
# collide with NVIDIA's stock libnccl.so.2) and exporting only sirclEp* symbols (exports_ep.map).
$(BUILD)/libsircl_ep.so: $(BUILD)/libsircl_ep.so.$(VERSION)
	ln -sf libsircl_ep.so.$(VERSION) $@
$(BUILD)/libsircl_ep.so.$(VERSION): $(EP_OBJECTS) $(BUILD)/libsircl.so.$(VERSION) exports_ep.map $(BUILD)/entries.ok Makefile
	$(CC) -shared -pthread $(LDFLAGS) $(HARDENING_LDFLAGS) -Wl,-soname,libsircl_ep.so.0 -Wl,-Bsymbolic-functions -Wl,--version-script=exports_ep.map -Wl,-rpath,'$$ORIGIN' -o $@ $(EP_OBJECTS) -ldl

# The kernel-entry check (tests/check_entries.c): the library's pack loader runs on the embedded fatbins
# through a stand-in CUDA driver (tests/fake_cuda.c) that reads their cubins offline, so every entry the
# loader names must be defined in every architecture's cubin. The library links only after it passes.
# The SASS cubin count per pack (code=sm_*; PTX code=compute_* provides JIT fallback without an ELF cubin).
ARCHITECTURES = $(words $(filter code=sm_%,$(subst $(comma), ,$(NVCCFLAGS))))
$(BUILD)/fake-cuda/libcuda.so.1: tests/fake_cuda.c | $(BUILD)
	mkdir -p $(BUILD)/fake-cuda
	$(CC) -std=c11 -O2 -fPIC -Wall -Wextra -Werror -fvisibility=hidden -shared -Wl,-soname,libcuda.so.1 -o $@ $<
$(BUILD)/check_entries: tests/check_entries.c $(BUILD)/kernelpack.o $(BUILD)/ep_pack.o $(BUILD)/cuda_api.o \
                        $(BUILD)/kernels_fatbin.o $(BUILD)/fold_fatbin.o $(BUILD)/links_fatbin.o \
                        $(BUILD)/p2p_fatbin.o $(BUILD)/ep_fatbin.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@ -ldl
$(BUILD)/entries.ok: $(BUILD)/check_entries $(BUILD)/fake-cuda/libcuda.so.1
	LD_LIBRARY_PATH=$(abspath $(BUILD)/fake-cuda) $(BUILD)/check_entries $(ARCHITECTURES)
	touch $@


# GPU-emulation tools: the kernel pack's test entry points for the mixed-group check.
emulation-tools: $(BUILD)/libsirclkp_test.so
$(BUILD)/libsirclkp_test.so: tests/emulation/kp_shim.c src/kernelpack.c src/cuda_api.c $(BUILD)/kernels_fatbin.o \
                            $(BUILD)/fold_fatbin.o $(BUILD)/links_fatbin.o $(BUILD)/p2p_fatbin.o
	$(CC) $(CFLAGS) -Isrc -fvisibility=hidden -shared -o $@ tests/emulation/kp_shim.c src/kernelpack.c \
	  src/cuda_api.c $(BUILD)/kernels_fatbin.o $(BUILD)/fold_fatbin.o $(BUILD)/links_fatbin.o $(BUILD)/p2p_fatbin.o -ldl

# A launcher-free MPI subset for nccl-tests (MPI=1 MPI_HOME=$(BUILD)/mpi-shim); see RUNBOOK.md.
mpi-shim: $(BUILD)/mpi-shim/lib/libmpi.so
$(BUILD)/mpi-shim/lib/libmpi.so: tools/mpi-shim/mpi_shim.c tools/mpi-shim/include/mpi.h
	mkdir -p $(BUILD)/mpi-shim/lib $(BUILD)/mpi-shim/include
	cp tools/mpi-shim/include/mpi.h $(BUILD)/mpi-shim/include/mpi.h
	$(CC) -std=c11 -O2 -fPIC -Wall -Wextra -Werror -shared -pthread -Itools/mpi-shim/include -o $@ tools/mpi-shim/mpi_shim.c

$(BUILD)/test_link_plan: tests/test_link_plan.c src/link_plan.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $@
$(BUILD)/test_kernelpack_cache: tests/test_kernelpack_cache.c $(BUILD)/kernelpack.o $(BUILD)/cuda_api.o \
                                $(BUILD)/kernels_fatbin.o $(BUILD)/fold_fatbin.o $(BUILD)/links_fatbin.o \
                                $(BUILD)/p2p_fatbin.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@ -ldl
check: all $(BUILD)/test_link_plan $(BUILD)/test_kernelpack_cache
	@status=0; \
	  $(BUILD)/test_link_plan || status=1; \
	  LD_LIBRARY_PATH=$(abspath $(BUILD)/fake-cuda) $(BUILD)/test_kernelpack_cache || status=1; \
	  $(PYTHON) tests/test_abi.py --library $(abspath $(BUILD)/libsircl.so) || status=1; \
	  $(PYTHON) tests/test_api.py --library $(abspath $(BUILD)/libsircl.so) || status=1; \
	  $(PYTHON) tests/test_bootstrap.py || status=1; \
	  $(PYTHON) tests/test_lifecycle.py --library $(abspath $(BUILD)/libsircl.so) || status=1; \
	  $(PYTHON) tests/test_engine_cpu.py --library $(abspath $(BUILD)/libsircl.so) || status=1; \
	  $(PYTHON) tests/test_shm_verbs.py || status=1; \
	  $(PYTHON) tests/test_vendored_sources.py || status=1; \
	  $(PYTHON) tests/test_p2p_native.py || status=1; \
	  $(PYTHON) tests/test_site_routes.py || status=1; \
	  $(PYTHON) tests/test_mpi_shim.py || status=1; \
	  $(PYTHON) tests/test_check_nccl_tests.py || status=1; \
	  $(PYTHON) tests/test_kernel_entries.py --build $(BUILD) || status=1; 	  $(PYTHON) tests/test_build_flags.py --library $(abspath $(BUILD)/libsircl.so) || status=1; 	  $(PYTHON) tests/test_source_snapshot.py || status=1; \
	  $(PYTHON) tests/test_docs_consistency.py || status=1; \
	  $(PYTHON) tests/test_teardown_race.py || status=1; \
	  $(PYTHON) tests/test_libsircl_hardening.py || status=1; \
	  exit $$status

# The check suites against a host library built with AddressSanitizer and UndefinedBehaviorSanitizer in
# $(BUILD)-asan. The sanitizer flags reach the sub-make through the environment, so the CFLAGS line above
# still appends the required flags. The interpreters that load the library preload the ASan runtime, which
# must come first in the process; leak detection is off because the interpreter's own allocations would
# dominate it.
.PHONY: check-asan
check-asan:
	ASAN_OPTIONS=detect_leaks=0 CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" LDFLAGS="-fsanitize=address,undefined" $(MAKE) BUILD=$(BUILD)-asan all
	LIBSIRCL_TEST_ASAN=1 LD_PRELOAD="$$($(CC) -print-file-name=libasan.so)" ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" LDFLAGS="-fsanitize=address,undefined" $(MAKE) BUILD=$(BUILD)-asan check

generate:
	$(PYTHON) tools/generate_api.py
clean:
	rm -rf $(BUILD)

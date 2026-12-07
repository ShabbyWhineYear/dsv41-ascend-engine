# Build libdsv41_mxfp4.so for ARM64 (Kunpeng-920 / ARMv8.2+dotprod) or x86_64 (Intel/AMD)
CXX ?= g++
UNAME_M := $(shell uname -m)
OUT ?= build/libdsv41_mxfp4.so
SRC := src/csrc/dsv41_mxfp4.cpp

COMMON_FLAGS := -O3 -shared -fPIC -std=c++17 -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
LDFLAGS := -lpthread

# Auto-detect libnuma (optional; falls back cleanly to syscall(SYS_mbind) when absent)
HAS_LIBNUMA := $(shell ldconfig -p 2>/dev/null | grep -q libnuma.so && echo 1 || echo 0)
ifeq ($(HAS_LIBNUMA),1)
  LDFLAGS += -lnuma
endif

ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS ?= -march=armv8.2-a+dotprod
else ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS ?= -march=native
else
  ARCH_FLAGS ?=
endif

.PHONY: all clean test

all: $(OUT)

$(OUT): $(SRC)
	@mkdir -p $(dir $(OUT))
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(SRC) -o $(OUT).tmp $(LDFLAGS)
	mv -f $(OUT).tmp $(OUT)
	@echo "[OK] Built $(OUT) for $(UNAME_M) ($(ARCH_FLAGS))"

clean:
	rm -rf build/

test: all
	PYTHONPATH=src python3 -u tests/test_numa_cpp.py
	PYTHONPATH=src python3 -u tests/test_pp_planner.py

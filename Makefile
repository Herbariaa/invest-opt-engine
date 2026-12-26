UNAME_S := $(shell uname -s)

CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic -shared -fPIC

ifeq ($(UNAME_S),Darwin)
  LIB := optengine/cpp/liboptengine.dylib
else
  LIB := optengine/cpp/liboptengine.so
endif

.PHONY: all native clean test

all: native

native: $(LIB)

$(LIB): optengine/cpp/solver.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: native
	PYTHONPATH=. python -m pytest -q

clean:
	rm -f optengine/cpp/liboptengine.dylib optengine/cpp/liboptengine.so

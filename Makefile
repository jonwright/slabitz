# slabitz host C library. Kernels are built separately by tools/build_all.py
# (Slang -> .cu -> .cubin, plus src/sbz_kernels_gen.h from slangc reflection).
#
#   make           -> build/libslabitz.so (the release library, only the symbols of
#                     include/slabitz.h) and build/libslabitz_internal.so (the same
#                     sources with the internal functions exported, for tests and bench)
#   make install   -> library, header and kernel fatbins under $(DESTDIR)$(PREFIX);
#                     needs build/kernels (sbz build-fatbins)
#   make build/fuzz_host_walk -> ASan/UBSan fuzz binary for the host walk (tests)
#   make clean     -> remove build artifacts
#
# CFLAGS may come from the environment; WARN and the visibility flag are always
# applied. Public entry points are marked SBZ_API (include/slabitz.h), internal
# ones shared between files SBZ_INTERNAL (src/sbz_backend.h).

CC      ?= cc
CFLAGS  ?= -O2
WARN    := -Wall -Wextra -std=c99 -D_POSIX_C_SOURCE=200809L
XFLAGS  := $(WARN) -Iinclude -fPIC -fvisibility=hidden
BUILD   := build
PREFIX  ?= /usr/local

# The ABI version: raise it with every incompatible change of include/slabitz.h.
SOVERSION := 0
SONAME    := libslabitz.so.$(SOVERSION)
VERSION   := $(shell sed -n 's/^\#define SBZ_VERSION_STRING "\(.*\)"/\1/p' include/slabitz.h)
KERNELS   ?= $(BUILD)/kernels

SRC      := host_walk sbz_cuda sbz_chain sbz_encode
LIB_OBJ  := $(SRC:%=$(BUILD)/%.o)
INT_OBJ  := $(SRC:%=$(BUILD)/internal/%.o)
HEADERS  := include/slabitz.h src/host_walk.h src/sbz_backend.h src/sbz_chain.h \
            src/sbz_encode.h src/sbz_kernels.h src/sbz_kernels_gen.h src/sbz_stage.h

.PHONY: all clean install

all: $(BUILD)/libslabitz.so $(BUILD)/$(SONAME) $(BUILD)/libslabitz_internal.so

$(BUILD) $(BUILD)/internal:
	mkdir -p $@

$(BUILD)/%.o: src/%.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(XFLAGS) -c -o $@ $<

$(BUILD)/internal/%.o: src/%.c $(HEADERS) | $(BUILD)/internal
	$(CC) $(CFLAGS) $(XFLAGS) -DSBZ_EXPORT_INTERNAL -c -o $@ $<

# ASan/UBSan fuzz binary for the bounded host frame walk. Built straight from
# host_walk.c so the walk code under test is the same object the library uses.
$(BUILD)/fuzz_host_walk: tests/fuzz_host_walk.c src/host_walk.c src/host_walk.h include/slabitz.h | $(BUILD)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    -Isrc -Iinclude -o $@ tests/fuzz_host_walk.c src/host_walk.c

$(BUILD)/fuzz_encode: tests/fuzz_encode.c src/sbz_encode.c $(HEADERS) | $(BUILD)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $(WARN) \
	    -Isrc -Iinclude -o $@ tests/fuzz_encode.c src/sbz_encode.c

# No RPATH in the libraries: they need only libc and libdl. A conda compiler
# (pixi, or a module env) bakes `-rpath <its env>/lib` into its specs file, and
# dlopen("libcuda.so.1") then searches that directory first: from a cvmfs env on a
# machine where that path is broken, every load hammers cvmfs. patchelf strips it,
# and the build fails if one is left. Without one (system gcc) patchelf is not used.
PATCHELF ?= patchelf
define no_rpath
	@has() { readelf -d $(1) | grep -q -E 'RPATH|RUNPATH'; }; \
	(readelf -d $(1) >/dev/null) || { rm -f $(1); exit 1; }; \
	if has; then echo "$(PATCHELF) --remove-rpath $(1)"; $(PATCHELF) --remove-rpath $(1); fi; \
	if has; then echo "error: $(1) has an RPATH/RUNPATH, which needs patchelf to remove" >&2; \
	    rm -f $(1); exit 1; fi
endef

$(BUILD)/libslabitz.so: $(LIB_OBJ)
	$(CC) -shared -Wl,-soname,$(SONAME) -o $@ $^ -ldl
	$(call no_rpath,$@)

# what a program linked with -Lbuild -lslabitz looks for at run time
$(BUILD)/$(SONAME): $(BUILD)/libslabitz.so
	ln -sf libslabitz.so $@

$(BUILD)/libslabitz_internal.so: $(INT_OBJ)
	$(CC) -shared -Wl,-soname,libslabitz_internal.so -o $@ $^ -ldl
	$(call no_rpath,$@)

LIBDIR = $(DESTDIR)$(PREFIX)/lib

install: $(BUILD)/libslabitz.so include/slabitz.h
	@want=$$(sed -n 's/^\#define SBZ_KERNELS_ID "\(.*\)"/\1/p' src/sbz_kernels_gen.h); \
	got=$$(cat $(KERNELS)/sbz_kernels.id 2>/dev/null); \
	if [ -z "$$want" ] || [ "$$got" != "$$want" ]; then \
	    echo "error: $(KERNELS) holds kernels '$$got', the library needs '$$want':" \
	         "build them first (sbz build-sm35 && sbz build-fatbins)" >&2; exit 1; fi
	install -d $(DESTDIR)$(PREFIX)/include $(LIBDIR)
	install -m 644 include/slabitz.h $(DESTDIR)$(PREFIX)/include/slabitz.h
	install -m 755 $(BUILD)/libslabitz.so $(LIBDIR)/libslabitz.so.$(VERSION)
	ln -sf libslabitz.so.$(VERSION) $(LIBDIR)/$(SONAME)
	ln -sf $(SONAME) $(LIBDIR)/libslabitz.so
	cd $(KERNELS) && find -L . -name '*.fatbin' | while read -r f; do \
	    install -D -m 644 "$$f" "$(abspath $(LIBDIR))/slabitz/kernels/$$f" || exit 1; done
	install -m 644 $(KERNELS)/sbz_kernels.id $(LIBDIR)/slabitz/kernels/sbz_kernels.id

clean:
	rm -f $(LIB_OBJ) $(INT_OBJ) $(BUILD)/libslabitz.so $(BUILD)/$(SONAME) \
	    $(BUILD)/libslabitz_internal.so $(BUILD)/fuzz_host_walk $(BUILD)/fuzz_encode

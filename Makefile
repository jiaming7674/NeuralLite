# Make's built-in default CC is "cc", which MSYS2 UCRT64 doesn't provide.
ifeq ($(origin CC),default)
CC := g++
endif

# Example to build: examples/$(MAIN).cpp  (override: make MAIN=xor)
MAIN   ?= game
TARGET := run$(if $(findstring mingw,$(shell $(CC) -dumpmachine)),.exe)

SDIR := neural/src

# Number type of the networks: float, or double for the gradient checks in tests.cpp.
# Each has its own object directory, so switching needs no clean.
PRECISION ?= $(if $(filter tests,$(MAIN)),double,float)
ODIR := bin$(if $(filter double,$(PRECISION)),/double)

# Locate the toolchain prefix (e.g. C:/msys64/ucrt64) from the compiler itself,
# so this works with both MSYS make and mingw32-make without path conversion issues.
TOOLCHAIN_LIB := $(dir $(shell $(CC) -print-file-name=libstdc++.a))
EIGEN_INC     ?= $(TOOLCHAIN_LIB)../include/eigen3

CFLAGS ?= -O3
INC    := -Ineural/inc -I$(EIGEN_INC) $(if $(filter double,$(PRECISION)),-DNEURAL_DOUBLE)
LIB    := -lraylib -lopengl32 -lwinmm -lgdi32

SRCS := network.cpp core.cpp layers/activation_layer.cpp layers/fc_layer.cpp
OBJS := $(addprefix $(ODIR)/,$(notdir $(SRCS:.cpp=.o)))
DEPS := $(OBJS:.o=.d) $(ODIR)/$(MAIN).d

vpath %.cpp $(SDIR) $(SDIR)/layers examples

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) $(ODIR)/$(MAIN).o $(ODIR)/main-$(MAIN).stamp
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(ODIR)/$(MAIN).o $(LIB)
	@echo "Create TARGET done !!"

$(ODIR)/%.o: %.cpp | $(ODIR)
	$(CC) $(CFLAGS) $(INC) -MMD -MP -c $< -o $@

$(ODIR):
	mkdir -p $(ODIR)

# One stamp per example; switching MAIN deletes the others, forcing a relink.
$(ODIR)/main-$(MAIN).stamp: | $(ODIR)
	@rm -f bin/main-*.stamp bin/double/main-*.stamp
	@touch $@

clean:
	rm -rf bin/*.o bin/*.d bin/main-*.stamp bin/double run run.exe

-include $(DEPS)

ARCH = sm_35
HOST_COMP = mpicc

TARGET = wave_mpi_cuda

# параметры запуска: make run NP=2 N=512 L=1 T=0.01
NP = 2
N = 256
L = pi
T = 0.01

all: $(TARGET)

$(TARGET): wave_mpi_cuda.cu
	nvcc -O3 -arch=$(ARCH) -ccbin $(HOST_COMP) -o $@ $< -lm

run: $(TARGET)
	mpirun -np $(NP) ./$(TARGET) $(N) $(L) $(T)

clean:
	rm -f $(TARGET)

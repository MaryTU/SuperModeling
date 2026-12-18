
NVCC = nvcc # Компилятор CUDA
ARCH ?= sm_35 # Архитектура GPU: sm_35 или sm_60
HOST_COMP ?= mpicc # Хост-компилятор MPI
NVCCFLAGS = -O3 -std=c++11 # Параметры компиляции

TARGET = wave3d_mpi_cuda # Имя исполняемого файла
SOURCE = wave3d_mpi_cuda.cu # Исходный файл

# Разрешённые архитектуры
VALID_ARCHS = sm_35 sm_60

# Проверка значения ARCH
ifeq ($(filter $(ARCH),$(VALID_ARCHS)),)
    $(error Ошибка: ARCH должен быть sm_35 или sm_60)
endif
ifneq ($(words $(ARCH)),1)
    $(error Ошибка: необходимо указать только одну архитектуру)
endif

.PHONY: all clean

# Основная цель
all: $(TARGET)

# Компиляция и линковка
$(TARGET): $(SOURCE)
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_COMP) $(NVCCFLAGS) -o $@ $< -lstdc++ -lm

# Удаление исполняемого файла
clean:
	rm -f $(TARGET) *.o

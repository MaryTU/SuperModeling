
#include <mpi.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

//   mpirun -np 2 ./wave3d_mpi_cuda --N=128,256,512 --L=1,pi --K=20 --save


inline double elapsed_seconds(const timespec& a, const timespec& b) {
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}
// Простой секундомер: start() запоминает момент, stop() возвращает прошедшее время.
struct Stopwatch {
    timespec t0;
    void start() { clock_gettime(CLOCK_MONOTONIC, &t0); }
    double stop() const {
        timespec t1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        return elapsed_seconds(t0, t1);
    }
};

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err__ = (call);                                                   \
        if (err__ != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err__));                                       \
            MPI_Abort(MPI_COMM_WORLD, 1);                                             \
        }                                                                             \
    } while (0)

#ifdef CUDA_AWARE_MPI
static const bool kCudaAware = true;   // в MPI передаются указатели на GPU
#else
static const bool kCudaAware = false;  // обмен через pinned-буферы хоста
#endif

static const double pi = 3.14159265358979323846;


// Разбиение числа процессов на 3 множителя 
struct Pair { int a0, a1; };
struct Tres { int a0, a1, a2; };
static Pair get_pair_del(int p) {
    Pair arr{1, p};
    int len_a = abs(arr.a0 - arr.a1);
    for (int i = 2; i <= p / 2; i++) {
        if (p % i != 0) continue;
        int pair = p / i;
        int len_new_min = abs(pair - i);
        if (len_new_min < len_a) {
            len_a = len_new_min;
            arr.a0 = i; arr.a1 = pair;
        }
    }
    return arr;
}
static Tres get_three_del(int p) {
    Tres arr{1, 1, p};
    int len_a = abs(arr.a0 - arr.a1) + abs(arr.a2 - arr.a1) + abs(arr.a2 - arr.a0);
    for (int i = 2; i <= p / 2; i++) {
        if (p % i != 0) continue;
        int considered = p / i;
        Pair arr_pair = get_pair_del(considered);
        int curr_len = abs(i - arr_pair.a0) + abs(arr_pair.a1 - arr_pair.a0) + abs(arr_pair.a1 - i);
        if (curr_len < len_a) {
            arr.a0 = i; arr.a1 = arr_pair.a0; arr.a2 = arr_pair.a1;
            len_a = curr_len;
        }
    }
    return arr;
}

// Условие устойчивости: tau <= h / sqrt(3) (все шаги равны, куб)
static double compute_ht(double h, double percent_of_max) {
    return h / 1.7320508075688772 * percent_of_max;
}


// Структуры вместо длинных списков аргументов. На хосте везде передаются по const&.
// В ядра по значению передаются только маленькие структуры (GridParams, Face).
struct Options {
    std::vector<int> Ns;     // размеры сетки (число узлов по каждой оси)
    std::vector<int> Ls;     // 0 -> L = 1, 1 -> L = pi
    int  K = 20;             // число временных слоёв (0..K-1)
    bool save = false;       // писать результат и ошибку на каждом шаге в бинарные файлы
    int  save_max_n = 128;   // защита диска: писать только если N <= save_max_n
    bool overlap = true;     // перекрытие обменов и счёта внутренней области
    Options() { Ns = {128, 256, 512}; Ls = {0, 1}; }
};
// Параметры одного расчёта: N узлов, K слоёв, L, шаги h/tau, r=tau^2/h^2, частота at.
struct Problem {
    int N = 0, K = 0;
    double L = 1.0;
    const char* Llabel = "1";
    double h = 0, tau = 0, r = 0;   // r = tau^2/h^2
    double at = 0;                  // частота a в аналитическом решении
};
// Локальный блок в padded-массиве (1 слой ghost-ячеек с каждой стороны)
struct GridParams {
    int N;                    // глобальное число узлов по оси
    int nx, ny, nz;           // локальные размеры блока
    int gx0, gy0, gz0;        // глобальные индексы первого узла блока
    long long sy, sz;         // шаги в padded-массиве: sy = nx+2, sz = (nx+2)*(ny+2)
};
// Грань блока: порядок 0:X- 1:X+ 2:Y- 3:Y+ 4:Z- 5:Z+ ; противоположная грань = f^1
struct Face {
    long long real_base;    // padded-индекс первой собственной ячейки грани
    long long ghost_base;   // padded-индекс первой ghost-ячейки напротив
    long long sa, sb;       // шаги по двум осям грани
    int na, nb;             // размеры грани
};
// Декомпозиция: координаты блока в решётке процессов, его размеры, смещения, 6 соседей.
struct Decomp {
    int rank = 0, size = 1;
    int dims[3];    // число блоков по осям
    int coord[3];   // координаты блока
    int n[3];       // размеры блока
    int off[3];     // глобальное смещение блока
    int nbr[6];     // соседи по граням (MPI_PROC_NULL, если соседа нет)
};
// Всё, что живёт на GPU и в pinned-памяти хоста
struct DeviceData {
    double* u[3];                 // 3 временных слоя (padded)
    double* d_err;                // |u - u_analytical| (padded), только если save
    double* h_pad;                // pinned буфер для сохранения слоя, только если save
    double* d_tab;                // таблицы множителей fx|fy|fz (3N)
    double* d_part_sum;           // частичные суммы по варпам
    double* d_part_max;           // частичные максимумы по варпам
    double* h_part_sum;
    double* h_part_max;
    Face    face[6];
    double* d_send[6];
    double* d_recv[6];
    double* h_send[6];            // pinned (не используются при CUDA-aware MPI)
    double* h_recv[6];
    cudaStream_t s_comp;          // длинная работа: внутренняя область, ошибка
    cudaStream_t s_comm;          // приоритетный поток: граничные слои, pack/unpack, копии
};
// Для вывода времени
enum TimerId {
    T_TOTAL = 0,   // полное время расчёта случая
    T_INIT,        // выделение памяти, таблицы, начальное условие
    T_SHELL,       // цикл: ядра граничных слоёв блока
    T_INNER,       // цикл: ядро внутренней области (при overlap - только неперекрытый остаток)
    T_PACK,        // ядра упаковки граней
    T_D2H,         // копирование граней GPU -> хост
    T_MPI,         // MPI_Irecv/Isend/Waitall
    T_H2D,         // копирование граней хост -> GPU
    T_UNPACK,      // ядра распаковки в ghost-ячейки
    T_ERR_KERNEL,  // ядро вычисления ошибки (редукция в варпах)
    T_ERR_HOST,    // копирование частичных сумм GPU -> хост + суммирование
    T_FILE_D2H,    // копирование слоёв GPU -> хост для записи
    T_FILE_WRITE,  // запись в файл
    T_FINAL,       // освобождение ресурсов + финальные MPI_Reduce
    T_COUNT
};
static const char* kTimerNames[T_COUNT] = {
    "total", "init", "shell", "inner", "pack", "d2h", "mpi", "h2d", "unpack",
    "err_kernel", "err_host", "file_d2h", "file_write", "final"
};
struct Timers { double t[T_COUNT]; };
// для вывода статистик
struct ErrStats {
    double sum = 0.0;       // сумма |ошибки| по слоям 1..K-1
    double max_all = 0.0;   // максимум ошибки за все слои 1..K-1
    double max_last = 0.0;  // максимум ошибки на последнем слое
};

// Ядра CUDA
static const int ERR_BLOCKS  = 512;
static const int ERR_THREADS = 256;
static const int ERR_WARPS   = ERR_BLOCKS * ERR_THREADS / 32;

__device__ __forceinline__ double shfl_down_d(double v, int o) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 9000
    return __shfl_down_sync(0xffffffffu, v, o);
#else
    return __shfl_down(v, o);
#endif
}

// Полный размер padded-массива локального блока: (nx+2)*(ny+2)*(nz+2).
inline size_t padded_cells(const GridParams& g) {
    return (size_t)(g.nx + 2) * (size_t)(g.ny + 2) * (size_t)(g.nz + 2);
}
// Индекс ячейки (i,j,k) в padded-массиве; +1 — сдвиг на ghost-слой.
inline long long pidx(const GridParams& g, int i, int j, int k) {
    return (long long)(k + 1) * g.sz + (long long)(j + 1) * g.sy + (long long)(i + 1);
}



// Начальное условие u^0 = phi(x,y,z) (множители по осям заранее посчитаны в таблице)
__global__ void init_kernel(
    double* __restrict__ u,
    const double* __restrict__ fx, const double* __restrict__ fy, const double* __restrict__ fz,
    double ct0, GridParams g
){
    // blockDim - сколько потоков в одном блоке
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    // Проверка что у нас нет задачи на координате
    if (i >= g.nx || j >= g.ny || k >= g.nz) return;
    int gi = g.gx0 + i, gj = g.gy0 + j, gk = g.gz0 + k;
    long long idx = (long long)(k + 1) * g.sz + (long long)(j + 1) * g.sy + (i + 1);
    bool bnd = (gi == 0 || gi == g.N - 1 || gj == 0 || gj == g.N - 1 || gk == 0 || gk == g.N - 1);
    u[idx] = bnd ? 0.0 : fx[gi] * fy[gj] * fz[gk] * ct0;
}

// Разностная схема в прямоугольной подобласти [i0,i0+ei) x [j0,j0+ej) x [k0,k0+ek).
//   u_new = a*u_cur + b*u_prev + r*(sum6 - 6*u_cur)
//   обычный шаг:    a = 2, b = -1, r = tau^2/h^2
//   первый шаг u^1: a = 1, b =  0, r = tau^2/(2h^2)  
// Узлы на глобальной границе обнуляются (на границах sin = 0).
__global__ void stencil_kernel(
    const double* __restrict__ u_cur, const double* __restrict__ u_prev, double* __restrict__ u_new,
    GridParams g, double a, double b, double r,
    int i0, int j0, int k0, int ei, int ej, int ek
){
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    int lk = blockIdx.z * blockDim.z + threadIdx.z;
    if (li >= ei || lj >= ej || lk >= ek) return;
    int i = i0 + li, j = j0 + lj, k = k0 + lk;

    int gi = g.gx0 + i, gj = g.gy0 + j, gk = g.gz0 + k;
    long long idx = (long long)(k + 1) * g.sz + (long long)(j + 1) * g.sy + (i + 1);

    if (gi == 0 || gi == g.N - 1 || gj == 0 || gj == g.N - 1 || gk == 0 || gk == g.N - 1) {
        u_new[idx] = 0.0;
        return;
    }
    double c = u_cur[idx];
    double s = (u_cur[idx - 1] + u_cur[idx + 1])
             + (u_cur[idx - g.sy] + u_cur[idx + g.sy])
             + (u_cur[idx - g.sz] + u_cur[idx + g.sz]);
    u_new[idx] = a * c + b * u_prev[idx] + r * (s - 6.0 * c);
}

// Упаковка / распаковка грани: линейный буфер buf[b*na + a] <-> ячейки padded-массива
template <bool PACK>
__global__ void face_kernel(double* __restrict__ buf, double* __restrict__ field, Face f){
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= f.na || b >= f.nb) return;
    long long bi = (long long)b * f.na + a;
    if (PACK) buf[bi] = field[f.real_base + (long long)a * f.sa + (long long)b * f.sb];
    else      field[f.ghost_base + (long long)a * f.sa + (long long)b * f.sb] = buf[bi];
}

// Ошибка |u - u_analytical| + редукция (sum, max) без разделяемой памяти:
// каждый поток накапливает свою часть (grid-stride), затем редукция внутри варпа
// через __shfl_down (cc 3.0); каждый варп пишет один частичный результат.
// Итог по варпам суммируется на хосте в фиксированном порядке (детерминированно).
__global__ void error_kernel(
    const double* __restrict__ u, double* __restrict__ err_out,   // может быть nullptr
    const double* __restrict__ fx, const double* __restrict__ fy, const double* __restrict__ fz,
    double ct, GridParams g, double* __restrict__ part_sum, double* __restrict__ part_max
){
    long long total  = (long long)g.nx * g.ny * g.nz;
    long long stride = (long long)gridDim.x * blockDim.x;
    double s = 0.0, m = 0.0;

    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride) {
        int i = (int)(t % g.nx);
        long long rest = t / g.nx;
        int j = (int)(rest % g.ny);
        int k = (int)(rest / g.ny);
        long long idx = (long long)(k + 1) * g.sz + (long long)(j + 1) * g.sy + (i + 1);
        double an = fx[g.gx0 + i] * fy[g.gy0 + j] * fz[g.gz0 + k] * ct;
        double e = fabs(u[idx] - an);
        if (err_out) err_out[idx] = e;
        s += e;
        m = fmax(m, e);
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += shfl_down_d(s, o);
        m = fmax(m, shfl_down_d(m, o));
    }
    if ((threadIdx.x & 31) == 0) {
        int w = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
        part_sum[w] = s;
        part_max[w] = m;
    }
}




// Хост: разбиение области
void split_axis(int N, int parts, int c, int& n, int& off) {
    // Вычисляем базовое количество узлов на одну часть и остаток от деления. Остаток означает, сколько дополнительных узлов нужно распределить между первыми частями
    int base = N / parts, rem = N % parts;
    // Определяем количество узлов для текущей части
    n   = base + (c < rem ? 1 : 0);
    // Вычисляем начальный индекс текущей части в общей сетке
    off = c * base + std::min(c, rem);
}
// Строит 3D-декомпозицию для rank/size: dims, coord, n, off, nbr[6].
void build_decomp(Decomp& dc, int N, int rank, int size){
    Tres t = get_three_del(size);
    int a[3] = {t.a0, t.a1, t.a2};
    // Сортируем три значения по возрастанию
    std::sort(a, a + 3);                 // самая длинная ось - z (грани z непрерывны в памяти)
    dc.rank = rank; dc.size = size;
    for (int i = 0; i < 3; i++) dc.dims[i] = a[i];
    // Определяем координату текущего MPI-процесса
    dc.coord[0] = rank % a[0];
    dc.coord[1] = (rank / a[0]) % a[1];
    dc.coord[2] = rank / (a[0] * a[1]);
    for (int i = 0; i < 3; i++) split_axis(N, a[i], dc.coord[i], dc.n[i], dc.off[i]);
    for (int f = 0; f < 6; f++) dc.nbr[f] = MPI_PROC_NULL;
    if (dc.coord[0] > 0)            dc.nbr[0] = rank - 1;
    if (dc.coord[0] < a[0] - 1)     dc.nbr[1] = rank + 1;
    if (dc.coord[1] > 0)            dc.nbr[2] = rank - a[0];
    if (dc.coord[1] < a[1] - 1)     dc.nbr[3] = rank + a[0];
    if (dc.coord[2] > 0)            dc.nbr[4] = rank - a[0] * a[1];
    if (dc.coord[2] < a[2] - 1)     dc.nbr[5] = rank + a[0] * a[1];
}
// Заполняет 6 структур Face (X±, Y±, Z±) для данного локального блока.
void make_faces(Face* face, const GridParams& g) {
    const int nx = g.nx, ny = g.ny, nz = g.nz;
    // X-
    face[0] = { pidx(g,0,0,0),      pidx(g,-1,0,0),   g.sy, g.sz, ny, nz };
    face[1] = { pidx(g,nx-1,0,0),   pidx(g,nx,0,0),   g.sy, g.sz, ny, nz };
    // Y
    face[2] = { pidx(g,0,0,0),      pidx(g,0,-1,0),   1, g.sz, nx, nz };
    face[3] = { pidx(g,0,ny-1,0),   pidx(g,0,ny,0),   1, g.sz, nx, nz };
    // Z
    face[4] = { pidx(g,0,0,0),      pidx(g,0,0,-1),   1, g.sy, nx, ny };
    face[5] = { pidx(g,0,0,nz-1),   pidx(g,0,0,nz),   1, g.sy, nx, ny };
}


// Хост: ресурсы GPU
// Выделяет GPU-память: 3 слоя u, d_err (если save), таблицы, буферы граней, pinned-буферы, 2 streams.
void device_setup(DeviceData& dd, const Decomp& dc, const GridParams& g, const Problem& pb, bool save){
    // Вычисляем количество элементов локального массива с учётом дополнительных граничных ячеек (ghost cells)
    const size_t P = padded_cells(g); 
    // Вычисляем, сколько байтов потребуется для хранения одного такого массива. Каждый элемент имеет тип double и занимает 8 байт
    const size_t bytes = P * sizeof(double);

    // Запускаем цикл три раза, потому что для расчёта волнового уравнения нам нужны три массива для хранения временных слоёв.
    for (int l = 0; l < 3; l++) {
        CUDA_CHECK(cudaMalloc(&dd.u[l], bytes)); // Выделяем на видеокарте память под очередной массив временного слоя
        CUDA_CHECK(cudaMemset(dd.u[l], 0, bytes));   // ghost-ячейки и "prev" слоя - нули (не NaN)
    }
    if (save) {
        CUDA_CHECK(cudaMalloc(&dd.d_err, bytes));
        CUDA_CHECK(cudaMemset(dd.d_err, 0, bytes));
        CUDA_CHECK(cudaMallocHost(&dd.h_pad, bytes));
    }

    // Таблицы множителей аналитического решения (вариант 6), как в исходной программе
    const int N = pb.N; 
    std::vector<double> tab(3 * (size_t)N); // Создаём на CPU временный массив tab из 3*N элементов типа double
    for (int i = 0; i < N; i++) {
        double x = i * pb.h;
        tab[i]         = std::sin(2.0 * pi * x / pb.L);
        tab[N + i]     = std::sin(pi * x / pb.L + pi);
        tab[2 * N + i] = std::sin(2.0 * pi * x / pb.L + 2.0 * pi);
    }
    // переносим таблицы на видеокарту
    CUDA_CHECK(cudaMalloc(&dd.d_tab, tab.size() * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dd.d_tab, tab.data(), tab.size() * sizeof(double), cudaMemcpyHostToDevice));
    // Выделяем память для подсчёта ошибки
    CUDA_CHECK(cudaMalloc(&dd.d_part_sum, ERR_WARPS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dd.d_part_max, ERR_WARPS * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&dd.h_part_sum, ERR_WARPS * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&dd.h_part_max, ERR_WARPS * sizeof(double)));

    // Подготавливаем описание всех шести граней локального блока: определяем их размеры и расположение, чтобы потом CUDA могла правильно упаковать и распаковать граничные значения
    make_faces(dd.face, g); 
    for (int f = 0; f < 6; f++) {
        dd.d_send[f] = dd.d_recv[f] = dd.h_send[f] = dd.h_recv[f] = nullptr;
        if (dc.nbr[f] == MPI_PROC_NULL) continue;
        // Вычисляем, сколько байтов нужно для хранения всех значений этой грани. na и nb - её размеры
        size_t fb = (size_t)dd.face[f].na * dd.face[f].nb * sizeof(double);
        CUDA_CHECK(cudaMalloc(&dd.d_send[f], fb)); // Выделяем на GPU память для граничных значений
        CUDA_CHECK(cudaMalloc(&dd.d_recv[f], fb)); // Выделяем на GPU память для значений, которые текущий процесс получит от соседа
        if (!kCudaAware) { // или выделяем на CPU
            CUDA_CHECK(cudaMallocHost(&dd.h_send[f], fb));
            CUDA_CHECK(cudaMallocHost(&dd.h_recv[f], fb));
        }
    }

    // Создаём две переменные для хранения минимального и максимального приоритетов CUDA-потоков
    int prio_lo = 0, prio_hi = 0;
    // Узнаём у CUDA, какой диапазон приоритетов доступен для CUDA-потоков на выбранной видеокарте.
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    // Создаём CUDA-поток s_comp для вычислений. Ему задаём самый низкий доступный приоритет.
    CUDA_CHECK(cudaStreamCreateWithPriority(&dd.s_comp, cudaStreamNonBlocking, prio_lo));
    // Создаём CUDA-поток s_comm для операций с граничными данными и обмена. Ему задаём самый высокий доступный приоритет
    CUDA_CHECK(cudaStreamCreateWithPriority(&dd.s_comm, cudaStreamNonBlocking, prio_hi));
}
// Освобождает всю GPU- и pinned-память, уничтожает streams.
void device_free(DeviceData& dd) {
    CUDA_CHECK(cudaStreamDestroy(dd.s_comp));
    CUDA_CHECK(cudaStreamDestroy(dd.s_comm));
    for (int l = 0; l < 3; l++) CUDA_CHECK(cudaFree(dd.u[l]));
    if (dd.d_err) CUDA_CHECK(cudaFree(dd.d_err));
    if (dd.h_pad) CUDA_CHECK(cudaFreeHost(dd.h_pad));
    CUDA_CHECK(cudaFree(dd.d_tab));
    CUDA_CHECK(cudaFree(dd.d_part_sum));
    CUDA_CHECK(cudaFree(dd.d_part_max));
    CUDA_CHECK(cudaFreeHost(dd.h_part_sum));
    CUDA_CHECK(cudaFreeHost(dd.h_part_max));
    for (int f = 0; f < 6; f++) {
        if (dd.d_send[f]) CUDA_CHECK(cudaFree(dd.d_send[f]));
        if (dd.d_recv[f]) CUDA_CHECK(cudaFree(dd.d_recv[f]));
        if (dd.h_send[f]) CUDA_CHECK(cudaFreeHost(dd.h_send[f]));
        if (dd.h_recv[f]) CUDA_CHECK(cudaFreeHost(dd.h_recv[f]));
    }
}


// Хост: вычисления
// Запускает stencil_kernel на подобласти [i0,i0+ei)×[j0,j0+ej)×[k0,k0+ek);
// подбирает конфигурацию блока под форму области.
void launch_box(
    cudaStream_t s, const double* cur, const double* prev, double* nw,
    const GridParams& g, double a, double b, double r,
    int i0, int j0, int k0, int ei, int ej, int ek
){
    if (ei <= 0 || ej <= 0 || ek <= 0) return;
    dim3 blk;
    if (ei == 1)      blk = dim3(1, 32, 8);
    else if (ej == 1) blk = dim3(32, 1, 8);
    else if (ek == 1) blk = dim3(32, 8, 1);
    else              blk = dim3(32, 4, 2);
    // сетка создается с округлением вверх, что бы все максимально уместить поэтому (blk.-1)/blk. - как доп блок но не полный если нет выходящих за рамки блока элементов
    dim3 grd((ei + blk.x - 1) / blk.x, (ej + blk.y - 1) / blk.y, (ek + blk.z - 1) / blk.z);
    // function<<<grid, block, shared_memory, stream>>> 
    // shared_memory	Дополнительная разделяемая память блока 
    // stream	CUDA-поток, в очередь которого помещается запуск
    stencil_kernel<<<grd, blk, 0, s>>>(cur, prev, nw, g, a, b, r, i0, j0, k0, ei, ej, ek);
    CUDA_CHECK(cudaGetLastError());
}
// Граничные слои блока (то, что нужно соседям): 6 непересекающихся пластин
void launch_shell(
    cudaStream_t s, const double* cur, const double* prev, double* nw,
    const GridParams& g, double a, double b, double r
){
    const int nx = g.nx, ny = g.ny, nz = g.nz;
    launch_box(s, cur, prev, nw, g, a, b, r, 0,      0,      0,      1,      ny,     nz);
    launch_box(s, cur, prev, nw, g, a, b, r, nx - 1, 0,      0,      1,      ny,     nz);
    launch_box(s, cur, prev, nw, g, a, b, r, 1,      0,      0,      nx - 2, 1,      nz);
    launch_box(s, cur, prev, nw, g, a, b, r, 1,      ny - 1, 0,      nx - 2, 1,      nz);
    launch_box(s, cur, prev, nw, g, a, b, r, 1,      1,      0,      nx - 2, ny - 2, 1);
    launch_box(s, cur, prev, nw, g, a, b, r, 1,      1,      nz - 1, nx - 2, ny - 2, 1);
}
// Считает только внутреннюю область [1,nx-2)×[1,ny-2)×[1,nz-2).
void launch_inner(
    cudaStream_t s, const double* cur, const double* prev, double* nw, 
    const GridParams& g, double a, double b, double r
){
    launch_box(s, cur, prev, nw, g, a, b, r, 1, 1, 1, g.nx - 2, g.ny - 2, g.nz - 2);
}



// Обмен гало-слоями для слоя `layer` (его граничные ячейки уже посчитаны)
void exchange_halo(double* layer, const Decomp& dc, DeviceData& dd, Timers& tm){
    Stopwatch sw;
    const dim3 blk(32, 8);
    auto face_grid = [&](int f) { // по номеру грани f определяет, сколько CUDA-блоков нужно для её обработки.
        return dim3((dd.face[f].na + blk.x - 1) / blk.x, (dd.face[f].nb + blk.y - 1) / blk.y);
    };
    auto face_bytes = [&](int f) { // вычисляет, сколько памяти занимает грань с номером f
        return (size_t)dd.face[f].na * dd.face[f].nb * sizeof(double);
    };

    // 1) упаковка
    sw.start();
    // Перебираем все шесть граней блока
    for (int f = 0; f < 6; f++) {
        // Проверяем, есть ли сосед за этой гранью
        if (dc.nbr[f] == MPI_PROC_NULL) continue;
        // Запускаем CUDA-ядро для упаковки граничных значений. Оно берёт нужные значения из массива layer и складывает их в отдельный буфер GPU dd.d_send[f]. Обрабатываемая грань описана в dd.face[f]. Ядро запускается в потоке dd.s_comm
        face_kernel<true><<<face_grid(f), blk, 0, dd.s_comm>>>(dd.d_send[f], layer, dd.face[f]);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(dd.s_comm));
    tm.t[T_PACK] += sw.stop();

    // 2) GPU -> хост
    if (!kCudaAware) {
        sw.start();
        for (int f = 0; f < 6; f++) {
            if (dc.nbr[f] == MPI_PROC_NULL) continue;
            // Копируем данные из буфера GPU dd.d_send[f] в буфер оперативной памяти dd.h_send[f]. Размер копирования задаётся face_bytes(f). cudaMemcpyDeviceToHost означает направление GPU -> CPU. Операция ставится в очередь потока dd.s_comm
            CUDA_CHECK(cudaMemcpyAsync(dd.h_send[f], dd.d_send[f], face_bytes(f), cudaMemcpyDeviceToHost, dd.s_comm));
        }
        CUDA_CHECK(cudaStreamSynchronize(dd.s_comm));
        tm.t[T_D2H] += sw.stop();
    }

    // 3) MPI (неблокирующие обмены сразу со всеми соседями)
    sw.start();
    MPI_Request req[12]; // Создаём массив для хранения запросов MPI
    int nreq = 0;
    for (int f = 0; f < 6; f++) {
        if (dc.nbr[f] == MPI_PROC_NULL) continue;
        // Выбираем место, куда будем получать данные. Если MPI поддерживает CUDA-aware, принимаем прямо в память GPU dd.d_recv[f]. Иначе принимаем в оперативную память CPU dd.h_recv[f]
        double* rbuf = kCudaAware ? dd.d_recv[f] : dd.h_recv[f];
        // от соседа по грани f приходит то, что он отправил со своей грани f^1 (тег = f^1)
        MPI_Irecv(rbuf, (int)(face_bytes(f) / sizeof(double)), MPI_DOUBLE,
                  dc.nbr[f], f ^ 1, MPI_COMM_WORLD, &req[nreq++]);
    }
    // запускаем отправку данных
    for (int f = 0; f < 6; f++) {
        if (dc.nbr[f] == MPI_PROC_NULL) continue;
        double* sbuf = kCudaAware ? dd.d_send[f] : dd.h_send[f];
        MPI_Isend(sbuf, (int)(face_bytes(f) / sizeof(double)), MPI_DOUBLE,
                  dc.nbr[f], f, MPI_COMM_WORLD, &req[nreq++]);
    }
    MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
    tm.t[T_MPI] += sw.stop();

    // 4) хост -> GPU
    if (!kCudaAware) {
        sw.start();
        for (int f = 0; f < 6; f++) {
            if (dc.nbr[f] == MPI_PROC_NULL) continue;
            CUDA_CHECK(cudaMemcpyAsync(dd.d_recv[f], dd.h_recv[f], face_bytes(f), cudaMemcpyHostToDevice, dd.s_comm));
        }
        CUDA_CHECK(cudaStreamSynchronize(dd.s_comm));
        tm.t[T_H2D] += sw.stop();
    }

    // 5) распаковка в ghost-ячейки (записываем значения, полученные от соседей, в дополнительные граничные ячейки нашего блока)
    sw.start();
    for (int f = 0; f < 6; f++) {
        if (dc.nbr[f] == MPI_PROC_NULL) continue;
        // Запускаем CUDA-ядро распаковки. Оно берёт полученные значения из буфера dd.d_recv[f] и записывает их в соответствующие ghost-ячейки массива layer. Обрабатываемую грань задаёт dd.face[f]
        face_kernel<false><<<face_grid(f), blk, 0, dd.s_comm>>>(dd.d_recv[f], layer, dd.face[f]);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(dd.s_comm));
    tm.t[T_UNPACK] += sw.stop();
}

// Ошибка слоя: (sum |e|, max |e|) в пределах локального блока. При save пишет |e| в d_err.
void compute_error(
    const double* layer, double ct, bool save, const GridParams& g, 
    DeviceData& dd, Timers& tm, double& out_sum, double& out_max
){
    Stopwatch sw;
    sw.start();
    error_kernel<<<ERR_BLOCKS, ERR_THREADS, 0, dd.s_comp>>>(
        layer, save ? dd.d_err : nullptr,
        dd.d_tab, dd.d_tab + g.N, dd.d_tab + 2 * (size_t)g.N,
        ct, g, dd.d_part_sum, dd.d_part_max);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(dd.s_comp));
    tm.t[T_ERR_KERNEL] += sw.stop();

    sw.start();
    CUDA_CHECK(cudaMemcpyAsync(dd.h_part_sum, dd.d_part_sum, ERR_WARPS * sizeof(double),
                               cudaMemcpyDeviceToHost, dd.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(dd.h_part_max, dd.d_part_max, ERR_WARPS * sizeof(double),
                               cudaMemcpyDeviceToHost, dd.s_comp));
    CUDA_CHECK(cudaStreamSynchronize(dd.s_comp));
    double s = 0.0, m = 0.0;
    for (int w = 0; w < ERR_WARPS; w++) {   // фиксированный порядок -> детерминированный результат
        s += dd.h_part_sum[w];
        m = std::max(m, dd.h_part_max[w]);
    }
    out_sum = s; out_max = m;
    tm.t[T_ERR_HOST] += sw.stop();
}

// Копирование слоя на хост и запись интерьера блока (без ghost) в бинарный файл
void save_layer(
    std::ofstream& f, const double* d_layer, const GridParams& g,
    DeviceData& dd, std::vector<double>& out, Timers& tm
){
    Stopwatch sw;
    sw.start();
    CUDA_CHECK(cudaMemcpyAsync(dd.h_pad, d_layer, padded_cells(g) * sizeof(double),
                               cudaMemcpyDeviceToHost, dd.s_comp));
    CUDA_CHECK(cudaStreamSynchronize(dd.s_comp));
    tm.t[T_FILE_D2H] += sw.stop();

    sw.start();
    for (int k = 0; k < g.nz; k++)
        for (int j = 0; j < g.ny; j++)
            std::memcpy(&out[((size_t)k * g.ny + j) * g.nx],
                        dd.h_pad + pidx(g, 0, j, k), (size_t)g.nx * sizeof(double));
    f.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(double));
    tm.t[T_FILE_WRITE] += sw.stop();
}







// Один расчёт (N, L)
void run_case(const Options& opt, int N, int Lid, int rank, int size){
    Timers tm; // для хранения времени расчета
    for (int i = 0; i < T_COUNT; i++) tm.t[i] = 0.0;
    Stopwatch sw_total, sw;

    MPI_Barrier(MPI_COMM_WORLD); 
    sw_total.start();
    sw.start(); 

    Problem pb; // все параметры задачи
    pb.N = N; pb.K = opt.K;
    pb.L = (Lid == 0) ? 1.0 : pi; pb.Llabel = (Lid == 0) ? "1" : "pi";
    // N узлов от 0 до L включительно -> h = L/(N-1).
    // В исходнике h = L/N, и последний узел (i = N-1) стоял в x = L-h, но принудительно
    // обнулялся -> ошибка O(h) на границе, которая затем расходилась по области.
    pb.h   = pb.L / (double)(N - 1); // шаг по сетки 
    pb.tau = compute_ht(pb.h, 0.8); // шаг по времени
    // вспомогательные коэффициенты для разностной схемы
    pb.r   = pb.tau * pb.tau / (pb.h * pb.h);
    pb.at  = pi * std::sqrt(4.0 / (pb.L * pb.L) + 1.0 / (pb.L * pb.L) + 4.0 / (pb.L * pb.L));


    
    Decomp dc; // Создаём объект dc, в котором будет храниться информация о том, какую часть общей сетки рассчитывает текущий MPI-процесс
    build_decomp(dc, N, rank, size);  // Разделяем общую сетку между всеми MPI-процессами
    // Проверяем, чтобы блок текущего процесса содержал хотя бы 3 узла по каждому направлению
    if (dc.n[0] < 3 || dc.n[1] < 3 || dc.n[2] < 3) { 
        if (rank == 0) fprintf(stderr, "Слишком много процессов для N=%d: блок меньше 3 узлов\n", N);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }



    GridParams g; // Создаём объект g, в котором будут храниться параметры локальной сетки
    g.N = N;
    g.nx = dc.n[0]; g.ny = dc.n[1]; g.nz = dc.n[2];
    g.gx0 = dc.off[0]; g.gy0 = dc.off[1]; g.gz0 = dc.off[2]; // координаты, с которых начинается локальный блок 
    g.sy = g.nx + 2; // Задаём количество элементов, на которое нужно сместиться в памяти, чтобы перейти к следующей строке по Y
    g.sz = (long long)(g.nx + 2) * (g.ny + 2); // чтобы перейти на следующий слой по Z
    const bool save = opt.save && N <= opt.save_max_n;


    // проверка, что задача помещается в память GPU (решение общее для всех процессов)
    {
        // Оцениваем память под три временных слоя решения, а если включено сохранение ошибки, ещё под один дополнительный массив
        size_t need = ((size_t)3 + (save ? 1 : 0)) * padded_cells(g) * sizeof(double)
                    + (size_t)3 * N * sizeof(double) + (size_t)64 * 1024 * 1024;
        size_t freeb = 0, totalb = 0; // Создаём переменные для свободной и общей памяти GPU
        CUDA_CHECK(cudaMemGetInfo(&freeb, &totalb)); // Запрашиваем у CUDA, сколько видеопамяти всего доступно и свободно
        int ok = (need < freeb) ? 1 : 0, ok_all = 1;
        // Проверяем всех MPI-процессов. Если хотя бы у одного не хватает памяти, результат ok_all станет равен 0 у всех процессов.
        MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!ok_all) {
            if (rank == 0) 
                printf("[N=%d L=%s] пропущено: не хватает памяти GPU (нужно ~%.2f GB на процесс)\n", N, pb.Llabel, need / 1e9);
            return;
        }
    }


    // Создаём объект dd, в котором будут храниться указатели на массивы GPU, CUDA-потоки и другие данные для работы видеокарты
    DeviceData dd;
    std::memset(&dd, 0, sizeof(dd)); // Заполняем весь объект нулями
    // Подготавливаем GPU: выделяем видеопамять для массивов, создаём CUDA-потоки и подготавливаем необходимые данные для расчёта
    device_setup(dd, dc, g, pb, save);


    // начальное условие u^0 на GPU
    {
        dim3 blk(32, 4, 2); // Задаём размер одного CUDA-блока 
        // Вычисляем количество CUDA-блоков по каждой координате, чтобы покрыть весь локальный участок сетки
        dim3 grd((g.nx + blk.x - 1) / blk.x, (g.ny + blk.y - 1) / blk.y, (g.nz + blk.z - 1) / blk.z);
        // рассчитывает начальное значение решения и записывает его в первый массив dd.u[0]
        init_kernel<<<grd, blk, 0, dd.s_comp>>>(dd.u[0], dd.d_tab, dd.d_tab + N, dd.d_tab + 2 * (size_t)N, std::cos(pi), g);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(dd.s_comp)); // Ждём, пока CUDA закончит выполнение начального ядра в потоке dd.s_comp (внутренние точки)
    }



    // файлы результатов и сохранение
    std::ofstream f_res, f_eps;
    std::vector<double> host_out;
    if (save) {
        char dir[256];
        std::snprintf(dir, sizeof(dir), "output_cuda/N%d_L%s_P%d", N, pb.Llabel, size);
        if (rank == 0) {
            mkdir("output_cuda", 0777);
            mkdir(dir, 0777);
            // meta.txt: описание раскладки блоков для последующей сборки в Python
            char mp[300];
            std::snprintf(mp, sizeof(mp), "%s/meta.txt", dir);
            std::ofstream meta(mp);
            meta << "N " << N << "\nL " << pb.L << "\nK " << pb.K << "\nP " << size
                 << "\ntau " << pb.tau << "\nh " << pb.h
                 << "\ndims " << dc.dims[0] << " " << dc.dims[1] << " " << dc.dims[2]
                 << "\n# rank ox oy oz nx ny nz  (файл rankR: K кадров по nx*ny*nz double, x меняется быстрее всего)\n";
            for (int r = 0; r < size; r++) {
                Decomp d2; build_decomp(d2, N, r, size);
                meta << r << " " << d2.off[0] << " " << d2.off[1] << " " << d2.off[2] << " "
                     << d2.n[0] << " " << d2.n[1] << " " << d2.n[2] << "\n";
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        char fp[300];
        std::snprintf(fp, sizeof(fp), "%s/result_rank%d.bin", dir, rank);
        f_res.open(fp, std::ios::binary);
        std::snprintf(fp, sizeof(fp), "%s/eps_rank%d.bin", dir, rank);
        f_eps.open(fp, std::ios::binary);
        host_out.resize((size_t)g.nx * g.ny * g.nz);
    }


    // Ждём, пока все ранее запущенные CUDA-операции завершатся
    CUDA_CHECK(cudaDeviceSynchronize());
    tm.t[T_INIT] += sw.stop();







    // ---------------- слой 0: обмен, ошибка, запись ----------------
    ErrStats es;
    double e_sum = 0.0, e_max = 0.0;
    // Обмениваемся граничными значениями начального слоя с соседними MPI-процессами
    exchange_halo(dd.u[0], dc, dd, tm);
    compute_error(dd.u[0], std::cos(pi), save, g, dd, tm, e_sum, e_max);   // для t=0 ошибка ~ 1e-16
    if (save) {
        save_layer(f_res, dd.u[0], g, dd, host_out, tm);
        save_layer(f_eps, dd.d_err, g, dd, host_out, tm);
    }


    // ---------------- цикл по времени: считаем слой t+1 ----------------
    for (int t = 0; t < pb.K - 1; t++) {
        const double* cur  = dd.u[t % 3]; // текущее время u
        double*       nw   = dd.u[(t + 1) % 3]; // временной шаг, который расчитываем
        const double* prev = (t == 0) ? cur : dd.u[(t + 2) % 3];   // на 1-м шаге b = 0, prev не влияет
        // коэффициенты для разностной схемы
        const double a_c = (t == 0) ? 1.0 : 2.0;
        const double b_c = (t == 0) ? 0.0 : -1.0;
        const double r_c = (t == 0) ? 0.5 * pb.r : pb.r;

        if (opt.overlap) {
            // внутренняя область считается асинхронно, пока идут обмены
            launch_inner(dd.s_comp, cur, prev, nw, g, a_c, b_c, r_c);
            sw.start();
            launch_shell(dd.s_comm, cur, prev, nw, g, a_c, b_c, r_c);
            CUDA_CHECK(cudaStreamSynchronize(dd.s_comm));
            tm.t[T_SHELL] += sw.stop();
        } else {
            sw.start();
            launch_shell(dd.s_comm, cur, prev, nw, g, a_c, b_c, r_c);
            CUDA_CHECK(cudaStreamSynchronize(dd.s_comm));
            tm.t[T_SHELL] += sw.stop();
            sw.start();
            launch_inner(dd.s_comp, cur, prev, nw, g, a_c, b_c, r_c);
            CUDA_CHECK(cudaStreamSynchronize(dd.s_comp));
            tm.t[T_INNER] += sw.stop();
        }

        exchange_halo(nw, dc, dd, tm);

        if (opt.overlap) {
            // сколько внутренняя область не успела посчитаться за время обмена
            sw.start();
            CUDA_CHECK(cudaStreamSynchronize(dd.s_comp));
            tm.t[T_INNER] += sw.stop();
        }


        // Рассчитываем ошибку нового временного слоя
        const double ct = std::cos(pb.at * pb.tau * (double)(t + 1) + pi);
        compute_error(nw, ct, save, g, dd, tm, e_sum, e_max);
        es.sum += e_sum;
        es.max_all = std::max(es.max_all, e_max);
        es.max_last = e_max;

        if (save) {
            save_layer(f_res, nw, g, dd, host_out, tm);
            save_layer(f_eps, dd.d_err, g, dd, host_out, tm);
        }
    }

    // ---------------- завершение ----------------
    sw.start();
    CUDA_CHECK(cudaDeviceSynchronize());
    double g_sum = 0.0, g_max_all = 0.0, g_max_last = 0.0;
    MPI_Reduce(&es.sum,      &g_sum,      1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&es.max_all,  &g_max_all,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&es.max_last, &g_max_last, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (save) { f_res.close(); f_eps.close(); }
    device_free(dd); // Освобождаем выделенную видеопамять
    tm.t[T_FINAL] += sw.stop();
    tm.t[T_TOTAL] = sw_total.stop();

    // максимум по процессам для каждого таймера
    double tmax[T_COUNT];
    MPI_Reduce(tm.t, tmax, T_COUNT, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const double avg = g_sum / ((double)N * N * N * (pb.K - 1));
        printf("\n[N=%d, L=%s, P=%d (%dx%dx%d), K=%d, overlap=%d, cuda_aware=%d, save=%d]\n",
               N, pb.Llabel, size, dc.dims[0], dc.dims[1], dc.dims[2], pb.K,
               (int)opt.overlap, (int)kCudaAware, (int)save);
        printf("  h=%.6e  tau=%.6e\n", pb.h, pb.tau);
        printf("  error: sum|e|=%.6e  avg|e|=%.6e  max|e|(all steps)=%.6e  max|e|(last)=%.6e\n",
               g_sum, avg, g_max_all, g_max_last);
        printf("  time, s (max over ranks):\n");
        for (int i = 0; i < T_COUNT; i++) printf("    %-11s %.6f\n", kTimerNames[i], tmax[i]);
        printf("CSV,%d,%s,%d,%d,%d,%.6e,%.6e,%.6e,%.6e", N, pb.Llabel, size, pb.K, (int)opt.overlap,
               g_sum, avg, g_max_all, g_max_last);
        for (int i = 0; i < T_COUNT; i++) printf(",%.6f", tmax[i]);
        printf("\n");
        fflush(stdout);
    }
}








// Разбор аргументов
std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> res;
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) res.push_back(s.substr(p, q - p));
        p = q + 1;
    }
    return res;
}
// Разбирает --N=, --L=, --K=, --save, --save_max_n=, --no-overlap.
Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--N=", 0) == 0) {
            o.Ns.clear();
            for (auto& tkn : split_csv(a.substr(4))) o.Ns.push_back(std::atoi(tkn.c_str()));
        } else if (a.rfind("--L=", 0) == 0) {
            o.Ls.clear();
            for (auto& tkn : split_csv(a.substr(4))) o.Ls.push_back(tkn == "pi" ? 1 : 0);
        } else if (a.rfind("--K=", 0) == 0) {
            o.K = std::atoi(a.c_str() + 4);
        } else if (a == "--save") {
            o.save = true;
        } else if (a.rfind("--save_max_n=", 0) == 0) {
            o.save_max_n = std::atoi(a.c_str() + 13);
        } else if (a == "--no-overlap") {
            o.overlap = false;
        }
    }
    return o;
}




int main(int argc, char** argv){
    Stopwatch sw;
    sw.start();
    MPI_Init(&argc, &argv);
    const double t_mpi_init = sw.stop();

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // выбор GPU по номеру процесса внутри узла + создание контекста CUDA (замеряем отдельно)
    sw.start();
    MPI_Comm local_comm; // Объявляем MPI-коммуникатор для процессов, находящихся на одном физическом узле
    // Разбиваем MPI_COMM_WORLD на группы процессов, которые могут совместно использовать память, то есть обычно запущены на одном узле. rank задаёт порядок процессов внутри новой группы, MPI_INFO_NULL означает, что дополнительные параметры не передаются, а local_comm получает созданный коммуникатор.
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local_comm);
    int local_rank = 0; 
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm); // Освобождаем созданный локальный MPI-коммуникатор: дальше он не нужен, поскольку local_rank уже сохранён.
    int ndev = 0; // переменная для количества GPU
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    CUDA_CHECK(cudaSetDevice(local_rank % ndev));
    CUDA_CHECK(cudaFree(0));   // принудительное создание контекста
    const double t_cuda_init = sw.stop();

    Options opt = parse_options(argc, argv);

    if (rank == 0) {
        printf("MPI+CUDA wave3d, variant 6. processes=%d, GPUs per node=%d\n", size, ndev);
        printf("CSV_HEADER,N,L,P,K,overlap,sum_err,avg_err,max_err_all,max_err_last");
        for (int i = 0; i < T_COUNT; i++) printf(",%s", kTimerNames[i]);
        printf("\n");
    }

    for (size_t in = 0; in < opt.Ns.size(); in++)
        for (size_t il = 0; il < opt.Ls.size(); il++)
            run_case(opt, opt.Ns[in], opt.Ls[il], rank, size);

    sw.start();
    MPI_Finalize();
    const double t_mpi_final = sw.stop();

    if (rank == 0)
        printf("\nprogram-level times, s: MPI_Init=%.6f  CUDA_ctx_init=%.6f  MPI_Finalize=%.6f\n",
               t_mpi_init, t_cuda_init, t_mpi_final);
    return 0;
}

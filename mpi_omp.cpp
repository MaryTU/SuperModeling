#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <malloc.h>
#include <exception>
#include <new>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

#include <ctime>



// Измерение времени
static inline double elapsed_seconds(const timespec& a, const timespec& b) {
    return (double)(b.tv_sec  - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}
struct Stopwatch {
    timespec t0;
    void start() { clock_gettime(CLOCK_MONOTONIC, &t0); }
    double stop() const {
        timespec t1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        return elapsed_seconds(t0, t1);
    }
};

const double pi = 3.14159265358979323846;

// Структуры
struct Pair{int a0,a1;};
struct Tres{int a0,a1,a2;};
struct Options {
    std::vector<int> Ns;     // размеры сетки (число узлов по каждой оси)
    std::vector<int> Ls;     // 0 -> L = 1, 1 -> L = pi
    int  K = 20;             // число временных слоёв (0..K-1)
    bool save = false;       // писать результат и ошибку на каждом шаге в бинарные файлы
    int  save_max_n = 128;   // защита диска: писать только если N <= save_max_n
    Options() { Ns = {128, 256, 512}; Ls = {0, 1}; }
};
struct Problem {
    int N = 0, K = 0;
    double L[3];
    const char* Llabel = "1";
    double h[3];
    double ht = 0.0;
};
// Локальный блок процесса
struct Block {
    int rank = 0, size = 1;
    Tres mult3part;       // число блоков по осям
    int num_rank[3];      // координаты блока
    int nxyz[3];          // фактические размеры блока
    int off[3];           // глобальные индексы первого узла блока
    double start[3];      // координаты первого узла блока
    size_t NNN = 0;       // число узлов в блоке
};
enum { F_X0 = 0, F_XN, F_Y0, F_YN, F_Z0, F_ZN };
// Гало-буферы: send - что отправляем, recv - что получили от соседей (nullptr, если соседа нет)
struct Halo {
    double* send[6];
    double* recv[6];
    Halo() { for (int i = 0; i < 6; i++) { send[i] = nullptr; recv[i] = nullptr; } }
};
struct ResidueStats {
    double sum = 0.0;
    double max = 0.0;
};
struct ErrStats {
    double sum = 0.0;       // сумма |ошибки| по слоям 1..K-1
    double max_all = 0.0;   // максимум ошибки за все слои 1..K-1
    double max_last = 0.0;  // максимум ошибки на последнем слое
};
enum TimerId {
    T_TOTAL = 0,   // полное время расчёта случая
    T_INIT,        // выделение памяти, начальное условие
    T_COMPUTE,     // разностная схема (OpenMP-циклы)
    T_PACK,        // упаковка граней в буферы
    T_MPI,         // MPI_Sendrecv
    T_ERR,         // вычисление ошибки (аналитика + редукция)
    T_FILE,        // запись файлов
    T_FINAL,       // освобождение ресурсов + финальные MPI_Reduce
    T_COUNT
};
static const char* kTimerNames[T_COUNT] = {
    "total", "init", "compute", "pack", "mpi", "err", "file", "final"
};
struct Timers { double t[T_COUNT]; };






// Разбиение числа процессов на 3 множителя 
Pair get_pair_del(int p);
Tres get_three_del(int p);
// Расчет максимального шага по времени
double compute_ht(double* h, int n_h, bool h_is_ewual, double percent_dola_of_max=0.5);
// начальное условие через аналитическое решение  
void findInintialConditional(double* u, const Problem& pb, double t0, const Block& blk);
// расчет одного шага по времени
void computeNextStep(double* u, double* u_next, double* u_current,
    const Block& blk, const Halo& halo, const Problem& pb,bool is_second_step = false);
// Обмен гало-слоями (sendRecv MPI)
void sendrecv_face(double* sbuf, double* rbuf, int count, int dest, int tag, Timers& tm);
void free_halo(Halo& halo);
void workWithBuffers(double* u, Halo& halo, const Block& blk, int nt, Timers& tm);
// Ошибка слоя: |u - u_analytical| записывается в analyt, и ищется максимум
ResidueStats computeResidue(double* u, double* analyt, const Problem& pb, double t0, const Block& blk);
// Запись слоя блока в бинарный файл 
void saveGridBinary( const double* data, const Block& blk, const char* dir, int ti, const char* label);
// Построение задачи и блока
Problem make_problem(int N, int K, int Lid);
// размер стороны блока с выравниванием по кэш-линии 
int find_size_side(int amount_cacheline, int mult3part, int N);
Block make_block(const Problem& pb, int rank, int size, const Tres& mult3part, int amount_element_at_cache_line);
// Полный пайплайн расчета по заданным N и L
void run_case(const Options& opt, int N, int Lid, int rank, int size, const Tres& mult3part);
// Разбор аргументов из терминала
Options parse_options(int argc, char** argv);
std::vector<std::string> split_csv(const std::string& s);








Pair get_pair_del(int p){
    Pair arr{1,p};
    int len_a = abs(arr.a0-arr.a1);
    for(int i = 2; i <= p/2; i++){
        if(p%i!=0) continue;
        int pair = p/i;
        int len_new_min = abs(pair-i);
        if(len_new_min<len_a){
            len_a = len_new_min;
            arr.a0 = i; arr.a1 = pair;
        }
    }
    return arr;
}
Tres get_three_del(int p){
    Tres arr{1,1,p};
    int len_a = abs(arr.a0-arr.a1)+abs(arr.a2-arr.a1)+abs(arr.a2-arr.a0);
    for(int i = 2; i <= p/2; i++){
        if(p%i!=0) continue;
        int considered = p/i;
        Pair arr_pair = get_pair_del(considered);
        int curr_len = abs(i-arr_pair.a0)+abs(arr_pair.a1-arr_pair.a0)+abs(arr_pair.a1-i);
        if(curr_len<len_a){
            arr.a0 = i; arr.a1 = arr_pair.a0; arr.a2 = arr_pair.a1;
            len_a = curr_len;
        }
    }
    return arr;
}

double compute_ht(double* h, int n_h, bool h_is_ewual, double percent_dola_of_max){
    // h_t <= 1/sqrt(1/hx^2 + 1/hy^2 + 1/hz^2)
    double ht;
    if(h_is_ewual) ht=h[0]/(double)1.7320508075688772; // sqrt(3)
    else{
        double hx2=h[0]*h[0],hy2=h[1]*h[1],hz2=h[2]*h[2];
        ht=(h[0]*h[1]*h[2])/std::sqrt(hy2*hz2+hx2*hz2+hx2*hy2);
    }
    return ht*percent_dola_of_max;
}
void findInintialConditional( double* u, const Problem& pb, double t0, const Block& blk){
    const double* L = pb.L; const double* h = pb.h;
    const int nx = blk.nxyz[0], ny = blk.nxyz[1], nz = blk.nxyz[2];
    double a = std::sqrt(4/(L[0]*L[0])+1/(L[1]*L[1])+4/(L[2]*L[2])) * pi;
    double _2pi = 2.0*pi;
    double _2pi_div_Lx = _2pi/L[0], pi_div_Ly = pi/L[1], _2pi_div_Lz = _2pi/L[2];

    // Для одного шага по времени потребуется памяти (nx+ny+nz)*8 байт - копейки
    double* factors = new double[nx + ny + nz + 1];
    // ИЗМЕНЕНО: координата считается как start + i*h, а не накоплением x += h
    // (накопление давало дрейф порядка N*eps в последних узлах).
    for(int i=0;i<nx;i++) factors[i] = std::sin(_2pi_div_Lx*(blk.start[0]+(double)i*h[0]));
    int idx_factor = nx;
    for(int i=0;i<ny;i++){
        factors[idx_factor] = std::sin(pi_div_Ly*(blk.start[1]+(double)i*h[1])+pi);
        idx_factor++;
    }
    for(int i=0;i<nz;i++){
        factors[idx_factor] = std::sin(_2pi_div_Lz*(blk.start[2]+(double)i*h[2])+_2pi);
        idx_factor++;
    }
    factors[idx_factor] = std::cos(a*t0+pi);

    // Считаем саму сетку
    int _2N = nx+ny;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int zi=0;zi<nz;zi++) for (int yi=0;yi<ny;yi++){
        size_t idx = ((size_t)zi*ny + yi)*nx;
        for (int xi=0;xi<nx;xi++){
            u[idx+xi] = factors[xi]*factors[nx+yi]*factors[_2N+zi]*factors[idx_factor];
        }
    }
    delete[] factors;
}
void computeNextStep( double* u, double* u_next, double* u_current,
    const Block& blk, const Halo& halo, const Problem& pb, bool is_second_step
){
    const double* h = pb.h; const double ht = pb.ht;
    // сокращаем количество умножений и делений
    const double tao_in2degree__del__h_in2degree = ht*ht/(h[0]*h[0]); // шаги равны
    const double half_tao_in2degree__del__h_in2degree = 0.5*tao_in2degree__del__h_in2degree;
    const int shift_y = blk.nxyz[0], shift_z = blk.nxyz[0]*blk.nxyz[1];

    const int nx = blk.nxyz[0], ny = blk.nxyz[1], nz = blk.nxyz[2];
    const int rx = blk.num_rank[0], ry = blk.num_rank[1], rz = blk.num_rank[2];
    const Tres mult3part = blk.mult3part;

    const double* gl_x0 = halo.recv[F_X0]; const double* gl_x1 = halo.recv[F_XN];
    const double* gl_y0 = halo.recv[F_Y0]; const double* gl_y1 = halo.recv[F_YN];
    const double* gl_z0 = halo.recv[F_Z0]; const double* gl_z1 = halo.recv[F_ZN];

    // какие глобальные грани задевает этот блок
    const bool side_x_start = (rx == 0);
    const bool side_x_end = (rx == mult3part.a0 - 1);
    const bool side_y_start = (ry == 0);
    const bool side_y_end = (ry == mult3part.a1 - 1);
    const bool side_z_start = (rz == 0);
    const bool side_z_end = (rz == mult3part.a2 - 1);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int zi = 0; zi < nz; zi++) 
    for (int yi = 0; yi < ny; yi++) {
        for (int xi = 0; xi < nx; xi++){
            const size_t idx_u = ((size_t)zi*ny + yi)*nx + xi;

            // Глобальная граница: условия 1 рода или периодические - в нашем случае всегда 0
            // (при 0 и при L sin = 0), поэтому просто обнуляем узел.
            if (
                (xi == 0 && side_x_start) || (xi == nx - 1 && side_x_end) || // x
                (yi == 0 && side_y_start) || (yi == ny - 1 && side_y_end) || // y
                (zi == 0 && side_z_start) || (zi == nz - 1 && side_z_end)    // z
            ){ u_current[idx_u] = 0; continue;}

            double u_ijkn = u_next[idx_u];      double u_ijk_n = u[idx_u];
            double u__ijk;      double u_iXjk;
            double u_i_jk;      double u_ijXk;
            double u_ij_k;      double u_ijkX;

            // Проверяем если сторона лежит около MPI
            // x
            if (xi == 0)            { u__ijk = gl_x0[zi*ny + yi];   u_iXjk = u_next[idx_u+1];}
            else if (xi == nx - 1)  { u_iXjk = gl_x1[zi*ny + yi];   u__ijk = u_next[idx_u-1];}
            else                    { u__ijk = u_next[idx_u-1];     u_iXjk = u_next[idx_u+1];}
            // y
            if (yi == 0)            { u_i_jk = gl_y0[zi*nx + xi];       u_ijXk = u_next[idx_u+shift_y];}
            else if (yi == ny - 1)  { u_ijXk = gl_y1[zi*nx + xi];       u_i_jk = u_next[idx_u-shift_y];}
            else                    { u_i_jk = u_next[idx_u-shift_y];   u_ijXk = u_next[idx_u+shift_y];}
            // z
            if (zi == 0)            { u_ij_k = gl_z0[yi*nx + xi];       u_ijkX = u_next[idx_u+shift_z];}
            else if (zi == nz - 1)  { u_ijkX = gl_z1[yi*nx + xi];       u_ij_k = u_next[idx_u-shift_z];}
            else                    { u_ij_k = u_next[idx_u-shift_z];   u_ijkX = u_next[idx_u+shift_z];}

            if(is_second_step){
                // u_ijk(n=1) = u_ijk(n=0) + tao^2/2 * 7point(n=0)
                u_current[idx_u] = u_ijkn + half_tao_in2degree__del__h_in2degree*(
                    (u__ijk - 6*u_ijkn + u_iXjk) + (u_i_jk + u_ijXk) + (u_ij_k + u_ijkX)
                );
                continue;
            }
            double before_bracket = 2*u_ijkn - u_ijk_n;
            double in_brackets = (u__ijk + u_iXjk) + (u_i_jk + u_ijXk) + (u_ij_k + u_ijkX) - 6*u_ijkn;
            u_current[idx_u] = before_bracket + tao_in2degree__del__h_in2degree*in_brackets;
        }
    } // end for
}

// Обмен гало-слоями 
void sendrecv_face(double* sbuf, double* rbuf, int count, int dest, int tag, Timers& tm){
    Stopwatch sw; sw.start();
    MPI_Sendrecv(
        sbuf, count, MPI_DOUBLE, dest, tag,
        rbuf, count, MPI_DOUBLE, dest, tag,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );
    tm.t[T_MPI] += sw.stop();
}
void free_halo(Halo& halo){
    for (int f = 0; f < 6; f++) {
        if (halo.send[f] != nullptr) { delete[] halo.send[f]; halo.send[f] = nullptr; }
        if (halo.recv[f] != nullptr) { delete[] halo.recv[f]; halo.recv[f] = nullptr; }
    }
}
void workWithBuffers(double* u, Halo& halo, const Block& blk, int nt, Timers& tm){
    // что бы не было утечек память проверяем что все буфферы пустые
    free_halo(halo);

    const int nx = blk.nxyz[0], ny = blk.nxyz[1], nz = blk.nxyz[2];
    const int nx_ny = nx*ny, nx_nz = nx*nz, ny_nz = ny*nz;
    const Tres mult3part = blk.mult3part;
    const int rank = blk.rank;
    const bool side_x_start = (blk.num_rank[0] == 0);
    const bool side_x_end   = (blk.num_rank[0] == mult3part.a0 - 1);
    const bool side_y_start = (blk.num_rank[1] == 0);
    const bool side_y_end   = (blk.num_rank[1] == mult3part.a1 - 1);
    const bool side_z_start = (blk.num_rank[2] == 0);
    const bool side_z_end   = (blk.num_rank[2] == mult3part.a2 - 1);
    Stopwatch sw;

    if(!side_x_start){
        sw.start();
        halo.send[F_X0] = new double[ny_nz]; halo.recv[F_X0] = new double[ny_nz];
        double* b = halo.send[F_X0];
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < ny_nz; i++) b[i] = u[(size_t)i*nx];
        tm.t[T_PACK] += sw.stop();
        sendrecv_face(halo.send[F_X0], halo.recv[F_X0], ny_nz, rank - 1, nt, tm);   // соседу по -x
    }
    if(!side_x_end){
        sw.start();
        halo.send[F_XN] = new double[ny_nz]; halo.recv[F_XN] = new double[ny_nz];
        double* b = halo.send[F_XN];
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < ny_nz; i++) b[i] = u[(size_t)i*nx + (nx-1)];
        tm.t[T_PACK] += sw.stop();
        sendrecv_face(halo.send[F_XN], halo.recv[F_XN], ny_nz, rank + 1, nt, tm);   // соседу по +x
    }

    if(!side_y_start){
        sw.start();
        halo.send[F_Y0] = new double[nx_nz]; halo.recv[F_Y0] = new double[nx_nz];
        double* b = halo.send[F_Y0];
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < nx_nz; i++){
            size_t zi = (size_t)i / nx, xi = (size_t)i % nx;
            b[i] = u[zi*nx_ny + xi];
        }
        tm.t[T_PACK] += sw.stop();
        sendrecv_face(halo.send[F_Y0], halo.recv[F_Y0], nx_nz, rank - mult3part.a0, nt, tm);   // -y
    }
    if(!side_y_end){
        sw.start();
        halo.send[F_YN] = new double[nx_nz]; halo.recv[F_YN] = new double[nx_nz];
        double* b = halo.send[F_YN];
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < nx_nz; i++){
            size_t zi = (size_t)i / nx, xi = (size_t)i % nx;
            b[i] = u[zi*nx_ny + (size_t)(ny-1)*nx + xi];
        }
        tm.t[T_PACK] += sw.stop();
        sendrecv_face(halo.send[F_YN], halo.recv[F_YN], nx_nz, rank + mult3part.a0, nt, tm);   // +y
    }

    if(!side_z_start){
        sw.start();
        halo.send[F_Z0] = new double[nx_ny]; halo.recv[F_Z0] = new double[nx_ny];
        double* b = halo.send[F_Z0];
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < nx_ny; i++) b[i] = u[i];
        tm.t[T_PACK] += sw.stop();
        sendrecv_face(halo.send[F_Z0], halo.recv[F_Z0], nx_ny, rank - mult3part.a0*mult3part.a1, nt, tm);   // -z
    }
    if(!side_z_end){
        sw.start();
        halo.send[F_ZN] = new double[nx_ny]; halo.recv[F_ZN] = new double[nx_ny];
        double* b = halo.send[F_ZN];
        const size_t base = (size_t)nx_ny*(nz-1);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < nx_ny; i++) b[i] = u[base + i];
        tm.t[T_PACK] += sw.stop();
        sendrecv_face(halo.send[F_ZN], halo.recv[F_ZN], nx_ny, rank + mult3part.a0*mult3part.a1, nt, tm);   // +z
    }
}

ResidueStats computeResidue(double* u, double* analyt, const Problem& pb, double t0, const Block& blk){
    double residue = 0.0;
    double maxim = 0.0;

    // Считаем аналитическое решение
    findInintialConditional(analyt, pb, t0, blk);

    // Считаем ошибку в каждой точке для графика
    const long long total = (long long)blk.nxyz[0]*blk.nxyz[1]*blk.nxyz[2];
    #pragma omp parallel for schedule(static) reduction(+:residue) reduction(max:maxim)
    for (long long i = 0; i < total; i++){
        double e = std::abs(u[i]-analyt[i]);
        analyt[i] = e;
        residue += e;
        if(e > maxim) maxim = e;
    }

    ResidueStats result;
    result.sum = residue;
    result.max = maxim;
    return result;
}

void saveGridBinary( const double* data, const Block& blk, const char* dir, int ti, const char* label){
    char fp[400];
    std::snprintf(fp, sizeof(fp), "%s/%s_ti%d_rank%d.bin", dir, label, ti, blk.rank);
    std::ofstream file(fp, std::ios::binary);
    if (!file) { std::cerr << "Cannot open " << fp << "\n"; return; }
    size_t count = (size_t)blk.nxyz[0] * blk.nxyz[1] * blk.nxyz[2];
    file.write(reinterpret_cast<const char*>(data), count * sizeof(double));
}

Problem make_problem(int N, int K, int Lid){
    Problem pb;
    pb.N = N; pb.K = K;
    double L = (Lid == 0) ? 1.0 : pi;
    pb.Llabel = (Lid == 0) ? "1" : "pi";
    for (int i = 0; i < 3; i++) {
        pb.L[i] = L;
        // ИСПРАВЛЕНО: N узлов от 0 до L включительно -> h = L/(N-1).
        // В justMPI.cpp было L/N: последний узел стоял в x = L-h, но принудительно обнулялся.
        pb.h[i] = pb.L[i] / (double)(N - 1);
    }
    pb.ht = compute_ht(&pb.h[0], 3, true, 0.8);
    return pb;
}

int find_size_side(int amount_cacheline, int mult3part, int N){
    int nx = N/mult3part;
    int residue = nx%amount_cacheline;
    int add_to_cline=(amount_cacheline-residue);
    if(residue !=0 && mult3part>1) nx = nx + add_to_cline;
    if(N-(mult3part-1)*nx <= 0) nx-=amount_cacheline;
    return nx;
}
Block make_block(const Problem& pb, int rank, int size, const Tres& mult3part, int amount_element_at_cache_line){
    Block b;
    b.rank = rank; b.size = size; b.mult3part = mult3part;
    const int a1_mult_a2 = mult3part.a0*mult3part.a1;
    b.num_rank[0] = rank%mult3part.a0;
    b.num_rank[1] = (rank / mult3part.a0) % mult3part.a1;
    b.num_rank[2] = rank / a1_mult_a2;
    const int parts[3] = {mult3part.a0, mult3part.a1, mult3part.a2};
    b.NNN = 1;
    for (int d = 0; d < 3; d++) {
        int base = find_size_side(amount_element_at_cache_line, parts[d], pb.N);
        // ИЗМЕНЕНО: берём фактический размер блока (последний блок по оси может отличаться от base)
        b.nxyz[d] = (b.num_rank[d] == parts[d]-1) ? pb.N - (parts[d]-1)*base : base;
        b.off[d]  = b.num_rank[d]*base;
        b.start[d] = (double)b.num_rank[d]*base*pb.h[d];
        b.NNN *= (size_t)b.nxyz[d];
    }
    return b;
}


void run_case(const Options& opt, int N, int Lid, int rank, int size, const Tres& mult3part){
    const int amount_element_at_cache_line = 64/(int)sizeof(double);
    Timers tm;
    for (int i = 0; i < T_COUNT; i++) tm.t[i] = 0.0;
    Stopwatch sw_total, sw;

    MPI_Barrier(MPI_COMM_WORLD);
    sw_total.start();
    sw.start();   //инициализация

    const Problem pb = make_problem(N, opt.K, Lid);
    const Block blk = make_block(pb, rank, size, mult3part, amount_element_at_cache_line);
    for (int d = 0; d < 3; d++) {
        if (blk.nxyz[d] < 3) {
            if (rank == 0) std::cerr << "N=" << N << ": слишком мелкие блоки при " << size << " процессах\n";
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
    }
    const size_t NNN = blk.NNN;
    const size_t NNNK = NNN*3;   // минимальное количество слоёв для схемы - 3

    // ставим ровно по кэш-линии
    const size_t CACHE_LINE = 64;
    double* output_grid = nullptr;
    double* analyt_grid = nullptr;
    void* raw = nullptr;
    void* raw2 = nullptr;
    if (posix_memalign(&raw,  CACHE_LINE, NNNK*sizeof(double)) != 0) throw std::bad_alloc();
    if (posix_memalign(&raw2, CACHE_LINE, NNN *sizeof(double)) != 0) throw std::bad_alloc();
    output_grid = static_cast<double*>(raw);
    analyt_grid = static_cast<double*>(raw2);

    // u^0 = phi(x,y,z)
    findInintialConditional(output_grid, pb, 0.0, blk);

    // файлы результатов
    const bool save = opt.save && N <= opt.save_max_n;
    char dir[256];
    dir[0] = '\0';
    if (save) {
        std::snprintf(dir, sizeof(dir), "output_mpi_omp/N%d_L%s_P%d", N, pb.Llabel, size);
        if (rank == 0) {
            mkdir("output_mpi_omp", 0777);
            mkdir(dir, 0777);
            char mp[300];
            std::snprintf(mp, sizeof(mp), "%s/meta.txt", dir);
            std::ofstream meta(mp);
            meta << "N " << N << "\nL " << pb.L[0] << "\nK " << pb.K << "\nP " << size
                 << "\nht " << pb.ht << "\nh " << pb.h[0]
                 << "\ndims " << mult3part.a0 << " " << mult3part.a1 << " " << mult3part.a2
                 << "\n# rank ox oy oz nx ny nz (x меняется быстрее всего); файлы: result_ti<t>_rank<r>.bin, eps_ti<t>_rank<r>.bin\n";
            for (int r = 0; r < size; r++) {
                Block b2 = make_block(pb, r, size, mult3part, amount_element_at_cache_line);
                meta << r << " " << b2.off[0] << " " << b2.off[1] << " " << b2.off[2] << " "
                     << b2.nxyz[0] << " " << b2.nxyz[1] << " " << b2.nxyz[2] << "\n";
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    tm.t[T_INIT] += sw.stop();

    // слой 0 -> слой 1
    Halo halo;
    ErrStats es;
    ResidueStats rs;

    // функция которая отправляет и принимает от других процессов гала-области
    workWithBuffers(output_grid, halo, blk, 0, tm);

    // Считаем отдельно второй шаг (u не нужно, но функция требует, использовать не будет)
    sw.start();
    computeNextStep(output_grid, output_grid, (output_grid+NNN), blk, halo, pb, /*is_second_step=*/true);
    tm.t[T_COMPUTE] += sw.stop();

    workWithBuffers((output_grid+NNN), halo, blk, 1, tm);

    sw.start();
    rs = computeResidue((output_grid+NNN), analyt_grid, pb, pb.ht, blk);   // t = h_t*1
    es.sum += rs.sum;
    es.max_all = std::max(es.max_all, rs.max);
    es.max_last = rs.max;
    tm.t[T_ERR] += sw.stop();

    if (save) {
        sw.start();
        saveGridBinary(output_grid,       blk, dir, 0, "result");
        saveGridBinary(output_grid + NNN, blk, dir, 1, "result");
        saveGridBinary(analyt_grid,       blk, dir, 1, "eps");
        tm.t[T_FILE] += sw.stop();
    }

    // ---------------- цикл по времени ----------------
    for(int ti=2; ti<pb.K; ti++){
        // у нас в output_grid 3 блока и мы будем самый старый затирать новыми значениями
        sw.start();
        computeNextStep(
            (output_grid+NNN*((ti+1)%3)), (output_grid+NNN*((ti+2)%3)), (output_grid+NNN*(ti%3)),
            blk, halo, pb, /*is_second_step=*/false
        );
        tm.t[T_COMPUTE] += sw.stop();

        workWithBuffers((output_grid+NNN*(ti%3)), halo, blk, ti, tm);

        sw.start();
        rs = computeResidue((output_grid+NNN*(ti%3)), analyt_grid, pb, pb.ht*ti, blk);
        es.sum += rs.sum;
        if (es.max_all < rs.max) es.max_all = rs.max;
        es.max_last = rs.max;
        tm.t[T_ERR] += sw.stop();

        if (save) {
            sw.start();
            saveGridBinary((output_grid+NNN*(ti%3)), blk, dir, ti, "result");
            saveGridBinary(analyt_grid,              blk, dir, ti, "eps");
            tm.t[T_FILE] += sw.stop();
        }
    }

    // ---------------- завершение ----------------
    sw.start();
    double g_sum = 0.0, g_max_all = 0.0, g_max_last = 0.0;
    MPI_Reduce(&es.sum,      &g_sum,      1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&es.max_all,  &g_max_all,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&es.max_last, &g_max_last, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    free_halo(halo);
    std::free(output_grid);
    std::free(analyt_grid);
    tm.t[T_FINAL] += sw.stop();
    tm.t[T_TOTAL] = sw_total.stop();

    // максимум по процессам для каждого таймера
    double tmax[T_COUNT];
    MPI_Reduce(tm.t, tmax, T_COUNT, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const double avg = g_sum / ((double)N * N * N * (pb.K - 1));
        printf("\n[N=%d, L=%s, P=%d (%dx%dx%d), threads=%d, K=%d, save=%d]\n",
               N, pb.Llabel, size, mult3part.a0, mult3part.a1, mult3part.a2,
               omp_get_max_threads(), pb.K, (int)save);
        printf("  h=%.6e  tau=%.6e\n", pb.h[0], pb.ht);
        printf("  error: sum|e|=%.6e  avg|e|=%.6e  max|e|(all steps)=%.6e  max|e|(last)=%.6e\n",
               g_sum, avg, g_max_all, g_max_last);
        printf("  time, s (max over ranks):\n");
        for (int i = 0; i < T_COUNT; i++) printf("    %-9s %.6f\n", kTimerNames[i], tmax[i]);
        printf("CSV,%d,%s,%d,%d,%d,%.6e,%.6e,%.6e,%.6e", N, pb.Llabel, size, omp_get_max_threads(), pb.K,
               g_sum, avg, g_max_all, g_max_last);
        for (int i = 0; i < T_COUNT; i++) printf(",%.6f", tmax[i]);
        printf("\n");
        fflush(stdout);
    }
}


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
Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--N=", 0) == 0) {
            o.Ns.clear();
            for (size_t k = 0; k < split_csv(a.substr(4)).size(); k++)
                o.Ns.push_back(std::atoi(split_csv(a.substr(4))[k].c_str()));
        } else if (a.rfind("--L=", 0) == 0) {
            o.Ls.clear();
            std::vector<std::string> t = split_csv(a.substr(4));
            for (size_t k = 0; k < t.size(); k++) o.Ls.push_back(t[k] == "pi" ? 1 : 0);
        } else if (a.rfind("--K=", 0) == 0) {
            o.K = std::atoi(a.c_str() + 4);
        } else if (a == "--save") {
            o.save = true;
        } else if (a.rfind("--save_max_n=", 0) == 0) {
            o.save_max_n = std::atoi(a.c_str() + 13);
        }
    }
    return o;
}


int main(int argc, char **argv){

    Stopwatch sw;
    sw.start();
    int provided = 0;
    // OpenMP-регионы не вызывают MPI -> достаточно FUNNELED
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    const double t_mpi_init = sw.stop();

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // номер процесса
    MPI_Comm_size(MPI_COMM_WORLD, &size); // число процессов

    // статическое блочное 3D-разбиение (каждый процесс привязан к геометрической области)
    Tres mult3part = get_three_del(size);
    Options opt = parse_options(argc, argv);

    if (rank==0) {
        std::cout << "MPI+OpenMP wave3d, variant 6. processes=" << size
                  << ", OpenMP threads per process=" << omp_get_max_threads() << std::endl;
        std::cout << "Mul1 " << mult3part.a0 << "\tMul2 " << mult3part.a1 << "\tMul3 " << mult3part.a2 << std::endl;
        printf("CSV_HEADER,N,L,P,threads,K,sum_err,avg_err,max_err_all,max_err_last");
        for (int i = 0; i < T_COUNT; i++) printf(",%s", kTimerNames[i]);
        printf("\n");
    }

    for (size_t in = 0; in < opt.Ns.size(); in++)
        for (size_t il = 0; il < opt.Ls.size(); il++)
            run_case(opt, opt.Ns[in], opt.Ls[il], rank, size, mult3part);

    sw.start();
    MPI_Finalize();
    const double t_mpi_final = sw.stop();

    if (rank == 0) printf("\nprogram-level times, s: MPI_Init=%.6f  MPI_Finalize=%.6f\n", t_mpi_init, t_mpi_final);
    return 0;
}

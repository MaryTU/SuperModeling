#include <iostream>
#include <fstream>
#include <iomanip>

// #include <chrono>    // time
#include <cstdio>
#include <cstring>  

#include <cstdlib>   // posix_memalign, std::free
#include <cstdint>   // uintptr_t
#include <cassert>   // assert
#include <malloc.h>   // _aligned_malloc

#include <cmath>
#include <omp.h>

#include "sub/header.h"

// int num_err = 0;
// std::cout << "err " << num_err++ << std::endl;

// using cloock = std::chrono::high_resolution_clock;
// using time_point  = std::chrono::time_point<cloock>;


#include <ctime>    // clock_gettime, CLOCK_MONOTONIC

static inline double elapsed_seconds(const timespec& a, const timespec& b) {
   return (double)(b.tv_sec  - a.tv_sec)
      + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}


/*
Var6 ex2

x  y  z 
П  1Р П

u(0,y,z,t)=u(Lx,y,z,t)          u_x(0,y,z,t)=u_x(Lx,y,z,t)
u(x,0,z,t)=0                    u(x,Ly,z,t)=0
u(x,y,0,t)=u(x,y,Lz,t)          u_z(x,y,0,t)=u_z(x,y,Lz,t)

u_(t=0)=fi(x,y,z)
u_t(t=0)=0

h_x*N=Lx,h_y*N=Ly,h_z*N=Lz
K - шаги по t

u_anlit = sin(2pi*x/Lx)*sin(pi*y/Ly + pi)*sin(2pi*z/Lz + 2pi)*cos(a*t+pi)
a = pi*sqrt(4*Lx^(-2)+1*Ly^(-2)+4*Lz^(-2))

7 точек
[ u_ijk(n+1) - 2u_ijkn + u_ijk(n-1) ]*h_t^2 = 
 = [ 
    (u_(i-1)jkn - 2u_ijkn + u_(i+1)jkn) 
    + (u_i(j-1)kn - 2u_ijkn + u_i(j+1)kn) 
    + (u_ij(k-1)n - 2u_ijkn + u_ij(k+1)n)
   ]/h^2 (разве тут не должен быть шаг везде разный h_x, h_y, h_z? - хотя у нас hx=hy=hz )

u_ijk(n+1) = 2u_ijkn - u_ijk(n-1) + 
   [ 
    (u_(i-1)jkn - 6u_ijkn + u_(i+1)jkn) 
    + (u_i(j-1)kn + u_i(j+1)kn) 
    + (u_ij(k-1)n + u_ij(k+1)n)
   ]/(h^2 * h_t^2)
u_ijk(n+1) = 2u_ijkn(1-3/(h^2 * h_t^2)) - u_ijk(n-1) + 
   + [ u_(i-1)jkn + u_(i+1)jkn    + u_i(j-1)kn + u_i(j+1)kn    + u_ij(k-1)n + u_ij(k+1)n ]/(h^2 * h_t^2)
*/


void dump_grid(const char* filename, const double* grid, int N, int K) {
   std::ofstream fout(filename);
   fout << std::setprecision(16);
   const int N3 = N * N * N;
   for (int i = 0; i < K * N3; ++i)
      fout << grid[i] << '\n';
}
void dump_grid_binary(const char* filename, const double* grid, int N, int K) {
   std::ofstream fout(filename, std::ios::binary);
   if (!fout) { std::cerr << "Cannot open " << filename << "\n"; return; }

   // header
   const char magic[8] = "GRIDv1\0";
   fout.write(magic, 8);
   int32_t header[3] = {N, K, (int32_t)sizeof(double)};
   fout.write(reinterpret_cast<const char*>(header), sizeof(header));

   // data
   const size_t total = (size_t)N * N * N * K;
   const size_t chunk_bytes = 64ull * 1024 * 1024;                 // 64 mb
   const size_t chunk_elems = chunk_bytes / sizeof(double);        // % 8=0, == 8 388 608

   const char* p = reinterpret_cast<const char*>(grid);
   size_t remaining_bytes = total * sizeof(double);

   while (remaining_bytes > 0) {
      size_t n = std::min(remaining_bytes, chunk_bytes);
      fout.write(p, static_cast<std::streamsize>(n));
      if (!fout) { std::cerr << "Write error at " << filename << "\n"; return; }
      p += n;
      remaining_bytes -= n;
   }
}

const double pi = 3.14159265358979323846;


/* Точка входа */
int main() {
   #pragma omp parallel
   {
      #pragma omp single
      printf("OpenMP threads: %d\n", omp_get_num_threads());
   }
   int Narr[3] = {128,256,512};
   double L_start[3] = {1.0, pi};

   // for(int Ni=0;Ni<1;Ni++)for(int Li=0;Li<1;Li++){
   for(int Ni=0;Ni<3;Ni++)for(int Li=0;Li<2;Li++){
   

   int N=Narr[Ni], K=20;
   double same_L = L_start[Li];
   std::cout<<"N:"<<N<<"\tL:"<<same_L<<std::endl;

   size_t NNNK = ((size_t)(N*N*N))*size_t(K);
   
   timespec t0, t1, t1_1, t2, t3, t4, t4_5, t5, t6;
   // std::cout<<NNNK;
   const char con_name_eps_file[31] = "output/consist_eps_grid128.bin";
   const char con_name_file[27] =     "output/consist_grid128.bin";
   const char omp_name_eps_file[30] = "output/openmp_eps_grid128.bin";
   const char omp_name_file[26] =     "output/openmp_grid128.bin";
   bool do_dump_cons =  false, 
        do_consistent = true, 
        do_openmp =     false,
        dump_openmp =   false,
        is_unix =       true;

   const int nD = 3;
   double L[3]={same_L, same_L, same_L};

   
   double h[3];
   for(int i=0;i<nD;i++) h[i]=L[i]/double(N-1);
   
   double h_t = compute_ht(&h[0],nD,true,0.8);
   // std::cout<<h_t;

   // всего N^3 (N_max=512) * 20 (шагов по времени) * 8 (байт double) = 2^30 *20 байт = 20*2^10 мбайт -> 20ГБ максимум памяти
   // про полюс: 
   //      2 десятиядерных процессора IBM POWER8 (каждое ядро имеет 8 потоков) всего 160 потоков
   //      Общая оперативная память 256 Гбайт (в узле 5 оперативная память 1024 Гбайт) с ЕСС контролем
   //      2 х 1 ТБ 2.5” 7K RPM SATA HDD - ууу hdd надо бы его избегать 
   // максимальное использование нитей 32 -> 4 ядра в лучшем случае
   // в интернете пишут что у IBM POWER8 12 ядер, хм
   // самое важное: одна кэш линия 128 байт

   // обновление от 20.10.26
   // теперь есть кластер starlink
  
   // time_point t0 = cloock::now();
   clock_gettime(CLOCK_MONOTONIC, &t0);

   // double *output_grid = new double[NNNK]; // при 128^3 и 20 шагов - где то пол гига, поэтому не паримся с памятью
   // double *analyt_grid = new double[NNNK];
   // double* output_grid = static_cast<double*>(_aligned_malloc(total_bytes,64));
   // double* analyt_grid = static_cast<double*>(_aligned_malloc(total_bytes,64));
   // для выравнивания по кэш линиям
   size_t total_bytes = NNNK * sizeof(double);
   size_t CACHE_LINE = 64;
   double* output_grid = nullptr;
   double* analyt_grid = nullptr;
   if (is_unix) {
      // POSIX-путь
      void* raw = nullptr;
      void* raw2 = nullptr;
      if (posix_memalign(&raw, CACHE_LINE, total_bytes) != 0) throw std::bad_alloc();
      if (posix_memalign(&raw2, CACHE_LINE, total_bytes) != 0) throw std::bad_alloc();
      
      output_grid = static_cast<double*>(raw);
      analyt_grid = static_cast<double*>(raw2);
   } 
   // else {
   //    // Widows-путь
   // #ifdef _WIN32
   //    output_grid = static_cast<double*>(_aligned_malloc(total_bytes, CACHE_LINE));
   //    analyt_grid = static_cast<double*>(_aligned_malloc(total_bytes, CACHE_LINE));
   //    if (!output_grid) throw std::bad_alloc();
   //    if (!analyt_grid) throw std::bad_alloc();
   // #else
   //    // На не-Windows системах _aligned_malloc недоступен,
   //    // но раз is_unix==false, сюда мы и не должны попадать.
   //    throw std::runtime_error("_aligned_malloc is Windows-only");
   // #endif
   // }

   // for (size_t i = 0; i < NNNK; i++)
   // {
   //    output_grid[i]=100.0;
   // }
   
   // // смотрим адресса в конце должно быть кратно 64 в десятичной
   // std::cout<<output_grid<<"\t"<<&output_grid[0]<<std::endl;
   // std::cout<<analyt_grid<<"\t"<<&analyt_grid[0]<<std::endl;

   // последовательный код
   if(do_consistent){
      // time_point t1 = cloock::now();
      clock_gettime(CLOCK_MONOTONIC, &t0);

      comput_full_analyt(analyt_grid, &L[0], &h[0], (double)0.0, h_t, 0.0,0.0,0.0, nD, K, N);
      // clock_gettime(CLOCK_MONOTONIC, &t1_1);
      // time_point t1_1 = cloock::now();
      // std::memcpy(output_grid, analyt_grid, NNNK*sizeof(double));
      clock_gettime(CLOCK_MONOTONIC, &t1);
      // time_point t2 = cloock::now();
      initial_conditions(output_grid, &L[0], &h[0], nD, N, true, analyt_grid);
      clock_gettime(CLOCK_MONOTONIC, &t2);
      
      boundary_conditions(output_grid, h_t, K, &L[0], &h[0], nD, N, true, analyt_grid);
      clock_gettime(CLOCK_MONOTONIC, &t3);
      // time_point t3 = cloock::now();
      difference_scheme(output_grid, &L[0], &h[0], h_t, nD, N, K);
      clock_gettime(CLOCK_MONOTONIC, &t4);
      // time_point t4 = cloock::now();
      if(do_dump_cons) dump_grid_binary(con_name_file, output_grid, N, K);
      clock_gettime(CLOCK_MONOTONIC, &t5);
      // time_point t5 = cloock::now();
      double mean_eps = std::abs(output_grid[0]-analyt_grid[0]);
      double min_eps = mean_eps, max_eps = mean_eps;
      double temp = 0.0;
      for(size_t i=1;i<NNNK;i++){ 
         analyt_grid[i] = std::fabs(output_grid[i]-analyt_grid[i]);
         mean_eps+=analyt_grid[i];
         if(analyt_grid[i]<min_eps) min_eps = analyt_grid[i];
         if(analyt_grid[i]>max_eps) max_eps = analyt_grid[i];
      }
      std::cout<<"mean eps: "<<mean_eps/(double)NNNK<<std::endl;
      std::cout<<"max  eps: "<<max_eps<<std::endl;
      std::cout<<"min  eps: "<<min_eps<<std::endl;
      clock_gettime(CLOCK_MONOTONIC, &t6);
      if(do_dump_cons)dump_grid_binary(con_name_eps_file, analyt_grid, N, K);
      
      // time_point t6 = cloock::now();


      // double elapsed_new_arr = std::chrono::duration<double>(t1 - t0).count();
      // double elapsed_compute_analyt = std::chrono::duration<double>(t1_1 - t1).count();
      // double elapsed_init_cond = std::chrono::duration<double>(t2 - t1_1).count();
      // double elapsed_bond_cond = std::chrono::duration<double>(t3 - t2).count();
      // double elapsed_diff_scheme = std::chrono::duration<double>(t4 - t3).count();
      // double elapsed_dump = std::chrono::duration<double>(t5 - t4).count();
      // double elapsed_dump_eps = std::chrono::duration<double>(t6 - t5).count();

      double elapsed_new_arr = elapsed_seconds(t0,t1);
      // double elapsed_compute_analyt = elapsed_seconds(t0,   t1);;
      double elapsed_init_cond = elapsed_seconds(t1,t2);
      double elapsed_bond_cond = elapsed_seconds(t2, t3);
      double elapsed_diff_scheme = elapsed_seconds(t3, t4);
      double elapsed_dump = elapsed_seconds(t4,t5);
      double elapsed_dump_eps = elapsed_seconds(t5,t6);

      std::cout << "elapsed_new_arr: " << elapsed_new_arr << std::endl;
      // std::cout << "elapsed_compute_analyt: " << elapsed_compute_analyt << std::endl;
      std::cout << "elapsed_init_cond (full analyt to output): " << elapsed_init_cond << std::endl;
      std::cout << "elapsed_bond_cond (init+bond honestly): " << elapsed_bond_cond << std::endl;
      std::cout << "elapsed_diff_scheme: " << elapsed_diff_scheme << std::endl;
      std::cout << "elapsed_dump: " << elapsed_dump << std::endl;
      std::cout << "elapsed_dump_eps: " << elapsed_dump_eps << std::endl;
   }



   // через openMP
   if(do_openmp){
      clock_gettime(CLOCK_MONOTONIC, &t1);
      // time_point t1 = cloock::now();
      openMP_comput_full_analyt(analyt_grid, &L[0], &h[0], (double)0.0, h_t, 0.0,0.0,0.0, nD, K, N);
      clock_gettime(CLOCK_MONOTONIC, &t2);
      // time_point t2 = cloock::now();
      openMP_initial_conditions(output_grid, &L[0], &h[0], nD, N, true, analyt_grid);
      clock_gettime(CLOCK_MONOTONIC, &t3);
      // time_point t3 = cloock::now();
      openMP_boundary_conditions(output_grid, h_t, K, &L[0], &h[0], nD, N, true, analyt_grid);
      clock_gettime(CLOCK_MONOTONIC, &t4);
      // time_point t4 = cloock::now();
      openMP_difference_scheme(output_grid, &L[0], &h[0], h_t, nD, N, K);
      clock_gettime(CLOCK_MONOTONIC, &t4_5);
      if (dump_openmp) dump_grid_binary(omp_name_file, output_grid, N, K);
      clock_gettime(CLOCK_MONOTONIC, &t5);
      // time_point t5 = cloock::now();
      openMP_find_eps(output_grid,analyt_grid,NNNK);
      clock_gettime(CLOCK_MONOTONIC, &t6);
      if (dump_openmp) dump_grid_binary(omp_name_eps_file, analyt_grid, N, K);
      // time_point t6 = cloock::now();

      // double elapsed_compute_analyt = std::chrono::duration<double>(t2 - t1).count();
      // double elapsed_init_cond = std::chrono::duration<double>(t3 - t2).count();
      // double elapsed_bond_cond = std::chrono::duration<double>(t4 - t3).count();
      // double elapsed_diff_scheme = std::chrono::duration<double>(t5 - t4).count();
      // double elapsed_eps = std::chrono::duration<double>(t6 - t4).count();
      double elapsed_compute_analyt = elapsed_seconds(t1,t2);
      double elapsed_init_cond = elapsed_seconds(t2,t3);
      double elapsed_bond_cond = elapsed_seconds(t3,t4);
      double elapsed_diff_scheme = elapsed_seconds(t4,t4_5);
      double elapsed_eps = elapsed_seconds(t5,t6);

      std::cout << "omp elapsed_compute_analyt: " << elapsed_compute_analyt << std::endl;
      std::cout << "omp elapsed_init_cond (full analyt to output): " << elapsed_init_cond << std::endl;
      std::cout << "omp elapsed_bond_cond (init+bond honestly): " << elapsed_bond_cond << std::endl;
      std::cout << "omp elapsed_diff_scheme: " << elapsed_diff_scheme << std::endl;
      std::cout << "omp elapsed_eps: " << elapsed_eps << std::endl;
   }

   // delete[] output_grid;
   // delete[] analyt_grid;
   // std::free(output_grid);
   // std::free(analyt_grid);
   // _aligned_free(output_grid);
   // _aligned_free(analyt_grid);
   if (is_unix) {
      std::free(output_grid);
      std::free(analyt_grid);
   } 
   // else {
   // #ifdef _WIN32
   //    _aligned_free(output_grid);
   //    _aligned_free(analyt_grid);
   // #endif
   // }

   }

   return 0;
}
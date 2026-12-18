#include <mpi.h>

#include <iostream>
#include <math.h>

#include <cstdlib>   // posix_memalign, std::free
#include <cstdint>   // uintptr_t
#include <cassert>   // assert
#include <malloc.h>   // _aligned_malloc

#include <exception>

#include <fstream>
#include <string>

#include <ctime>
static inline double elapsed_seconds(const timespec& a, const timespec& b) {
   return (double)(b.tv_sec  - a.tv_sec)
      + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

const double pi = 3.14159265358979323846;

struct ResidueStats {
    double sum = 0.0;
    double min = 999.9; // С учетом что у нас ошибки меньше 1, число даже с перебором
    double max = 0.0;
};

struct Pair{int a0,a1;};
struct Tres{int a0,a1,a2;};

Pair get_pair_del(int p);
Tres get_three_del(int p);

Pair get_pair_del(int p){
    // static int arr[2] = {1,p}; // сброс static массивов а то баг
    // arr[0]=1;arr[1]=p;
    Pair arr{1,p};
    int len_a = abs(arr.a0-arr.a1);
    // std::cout<<p<<"\n";    
    for(int i = 2; i <= p/2; i++){
        if(p%i!=0) continue;

        int pair = p/i;
        int len_new_min = abs(pair-i);
        // std::cout<<"i"<<i<<"\t"<<pair<<"\tlen_old"<<len_a<<"\tlen_new"<<len_new_min<<std::endl;
        if(len_new_min<len_a){ 
            len_a = len_new_min;
            arr.a0 = i; arr.a1 = pair;
        }
    }    

    return arr;
}

Tres get_three_del(int p){
    // int arr[3] = {1,1,p};
    Tres arr{1,1,p};
    int len_a = abs(arr.a0-arr.a1)+abs(arr.a2-arr.a1)+abs(arr.a2-arr.a0);
        
    for(int i = 2; i <= p/2; i++){
        if(p%i!=0) continue;

        int considered = p/i;
        Pair arr_pair = get_pair_del(considered);
        int curr_len = abs(i-arr_pair.a0)+abs(arr_pair.a1-arr_pair.a0)+abs(arr_pair.a1-i);

        // std::cout<<"i:"<<i<<"\tconsir:"<<considered<<"\tm1:"<<*arr_pair<<"\tm2:"<<*(arr_pair+1)<<"\n";

        if(curr_len<len_a){
            arr.a0 = i; arr.a1 = arr_pair.a0; arr.a2 = arr_pair.a1; 
            len_a = curr_len;
        }
    }

    return arr;
}


double compute_ht(double* h, int n_h, bool h_is_ewual, double percent_dola_of_max=0.5){
    // h_t <= 1/sqrt(1/hx^2 + 1/hy^2 + 1/hz^2) = 1/sqrt((hy^2*hz^2+hx^2*hz^2+hx^2*hy^2)/(hx^2*hy^2*hz^2))
    // h_.=1 -> h_t<=1/sqrt(3) =~ 0.57735
    // (hx*hy*hz)/sqrt(hy2*hz2+hx2*hz2+hx2*hy2), hx2=hx^2 hy2=hy^2 hz2=hz^2 - получаем 8* и 1/ против 3* и 4/ (по тактам выигрывает для double)
    double ht;

    if(h_is_ewual) ht=h[0]/(double)1.7320508075688772; // 1.7320508075688772 = sqrt(3)
    else{ // тут бы хорошо дописать для произвольного n_h, но это нам не нужно
        double hx2=h[0]*h[0],hy2=h[1]*h[1],hz2=h[2]*h[2];
        ht=(h[0]*h[1]*h[2])/std::sqrt(hy2*hz2+hx2*hz2+hx2*hy2);
    }

    return ht*percent_dola_of_max;
}


void findInintialConditional(
    double* u, double* L, double* h, double t0,
    double x_start, double y_start, double z_start,
    int* nN // размеры каждого направления из {x,y,z}
){
    int nx = *nN; int ny = *(nN+1); int nz = *(nN+2);
    double a = std::sqrt(4/(L[0]*L[0])+1/(L[1]*L[1])+4/(L[2]*L[2])) * pi;
    double _2pi = 2.0*pi;
    double _2pi_div_Lx = _2pi/L[0], pi_div_Ly = pi/L[1], _2pi_div_Lz = _2pi/L[2];  

    // Для одного шага по времени потребуется памяти 3*N*8 = 24*N байт -> при 512 12Кб (не страшно по памяти), а по времени копейки
    double* factors = new double[nx + ny + nz + 1];
    double xyz[3] = {x_start,y_start,z_start};
    // считаем по x
    for(int i=0;i<nx;i++){
        factors[i] = std::sin(_2pi_div_Lx*xyz[0]);
        xyz[0]+=h[0];
    }
    int idx_factor = nx;
    // считаем по y
    for(int i=0;i<ny;i++){
        factors[idx_factor] = std::sin(pi_div_Ly*xyz[1]+pi);
        xyz[1]+=h[1];
        idx_factor++;
    }
    // считаем по z
    for(int i=0;i<nz;i++){
        factors[idx_factor] = std::sin(_2pi_div_Lz*xyz[2]+_2pi);
        xyz[2]+=h[2];
        idx_factor++;
    }
    // считаем t
    factors[idx_factor] = std::cos(a*t0+pi);
    // double u_anlit = std::sin(2*pi*xyz[0]/L[0])*std::sin(pi*xyz[1]/L[1]+pi)*std::sin(2*pi*xyz[2]/L[2]+2*pi)*std::cos(a*t+pi);
    
    // Считаем саму сетку
    size_t idx = 0;
    int _2N = nx+ny;
    for (int zi=0;zi<nz;zi++) for (int yi=0;yi<ny;yi++) for (int xi=0;xi<nx;xi++){
        u[idx] = factors[xi]*factors[nx+yi]*factors[_2N+zi]*factors[idx_factor];
        idx++;
    }
    delete[] factors;
}


void computeNextStep(
    double* u, double* u_next, double* u_current,
    int* nxyz, // {nx,ny,nz} - количество элементов в блоке
    int* num_rank, // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
    Tres mult3part, // общее количество блоков по каждой оси
    double* gl_x0, double* gl_x1, double* gl_y0, double* gl_y1, double* gl_z0, double* gl_z1, // гала слои от других MPI процессов, если их нет то используем nullptr
    double* h, double* L, double ht, size_t NNNK,
    bool is_second_step = false
){
    // сокращаем количество умножений и делений
    double tao_in2degree__del__h_in2degree = ht*ht/(h[0]*h[0]); // считаем только если шаги все равны
    double half_tao_in2degree__del__h_in2degree = 0.5*tao_in2degree__del__h_in2degree; 
    int shift_y = nxyz[0], shift_z = nxyz[0]*nxyz[1];

    const int nx = nxyz[0], ny = nxyz[1], nz = nxyz[2];
    const int nx_ny = nx*ny, nx_nz = nx*nz, ny_nz = ny*nz; 
    const int rx = num_rank[0], ry = num_rank[1], rz = num_rank[2];

    // какие глобальные грани задевает этот блок
    const bool side_x_start = (rx == 0);
    const bool side_x_end = (rx == mult3part.a0 - 1);
    const bool side_y_start = (ry == 0);
    const bool side_y_end = (ry == mult3part.a1 - 1);
    const bool side_z_start = (rz == 0);
    const bool side_z_end = (rz == mult3part.a2 - 1);

    size_t idx_u = -1;
    for (int zi = 0; zi < nz; zi++) for (int yi = 0; yi < ny; yi++) for (int xi = 0; xi < nx; xi++){
        idx_u++;

        // проверяем граничные условия (лежит ли значение на глобальной границе или сосед MPI) 
        // глобальная граница
        // Периодические граничные условия, но они тоже всегда будт равны 0 в нашем случае (при 0 и при Lx или Lz sin = 0)
        if ( 
            (xi == 0 && side_x_start) || (xi == nx - 1 && side_x_end) || // x
            (yi == 0 && side_y_start) || (yi == ny - 1 && side_y_end) || // y
            (zi == 0 && side_z_start) || (zi == nz - 1 && side_z_end)    // z
        ){ u_current[idx_u] = 0; continue;} // выходим с расчета точки, если это глобальная граница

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

        // если это внутренний элемет считаем сразу по разностной схеме
        if(is_second_step){
            // u_ijk(n=1) = u_ijk(n=0) + tao^2/2 * 7point(n=0)
            // 7point(n=0) = [ 
            //    (u_(i-1)jkn - 6*u_ijkn + u_(i+1)jkn) 
            //    + (u_i(j-1)kn + u_i(j+1)kn) 
            //    + (u_ij(k-1)n + u_ij(k+1)n)
            // ]/h^2
            u_current[idx_u] = u_ijkn + half_tao_in2degree__del__h_in2degree*(
                (u__ijk - 6*u_ijkn + u_iXjk) + (u_i_jk + u_ijXk) + (u_ij_k + u_ijkX)
            );
            continue;
        }
        // else
        double before_bracket = 2*u_ijkn - u_ijk_n;
        double in_brackets = (u__ijk + u_iXjk) + (u_i_jk + u_ijXk) + (u_ij_k + u_ijkX) - 6*u_ijkn;
        u_current[idx_u] = before_bracket + tao_in2degree__del__h_in2degree*in_brackets;

    } // end for
}


void workWithBuffers(
    double* u, // рассчитанная область на отправку
    // отправляем соседям гала-слои предворительно собрав их в буферы
    double*& buff_x0, double*& buff_xn, 
    double*& buff_y0, double*& buff_yn, 
    double*& buff_z0, double*& buff_zn,
    // и буфферы для принятия значений
    double*& get_buff_x0, double*& get_buff_xn, 
    double*& get_buff_y0, double*& get_buff_yn, 
    double*& get_buff_z0, double*& get_buff_zn,

    int* nxyz, // {nx,ny,nz} - количество элементов в блоке
    int* num_rank, // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
    int rank,
    Tres mult3part, // общее количество блоков по каждой оси
    size_t NNNK,
    int nt // номер шага будем использовать как тэг
){
    // что бы не было утечек память проверяем что все буфферы пустые
    if(buff_x0!=nullptr){delete[] buff_x0; buff_x0=nullptr;} if(buff_xn!=nullptr){delete[] buff_xn; buff_xn=nullptr;}
    if(buff_y0!=nullptr){delete[] buff_y0; buff_y0=nullptr;} if(buff_yn!=nullptr){delete[] buff_yn; buff_yn=nullptr;}
    if(buff_z0!=nullptr){delete[] buff_z0; buff_z0=nullptr;} if(buff_zn!=nullptr){delete[] buff_zn; buff_zn=nullptr;}
    // И тоже самое для буфферов в которые записываем
    if(get_buff_x0!=nullptr){delete[] get_buff_x0; get_buff_x0=nullptr;} if(get_buff_xn!=nullptr){delete[] get_buff_xn; get_buff_xn=nullptr;}
    if(get_buff_y0!=nullptr){delete[] get_buff_y0; get_buff_y0=nullptr;} if(get_buff_yn!=nullptr){delete[] get_buff_yn; get_buff_yn=nullptr;}
    if(get_buff_z0!=nullptr){delete[] get_buff_z0; get_buff_z0=nullptr;} if(get_buff_zn!=nullptr){delete[] get_buff_zn; get_buff_zn=nullptr;}


    const int nx = nxyz[0], ny = nxyz[1], nz = nxyz[2];
    const int nx_ny = nx*ny, nx_nz = nx*nz, ny_nz = ny*nz; 
    const int num_rank_x = num_rank[0], num_rank_y = num_rank[1], num_rank_z = num_rank[2];
    // переменные определяющие положение блока
    const bool side_x_start = (num_rank_x == 0);
    const bool side_x_end = (num_rank_x == mult3part.a0 - 1);
    const bool side_y_start = (num_rank_y == 0);
    const bool side_y_end = (num_rank_y == mult3part.a1 - 1);
    const bool side_z_start = (num_rank_z == 0);
    const bool side_z_end = (num_rank_z == mult3part.a2 - 1);

    // MPI_Send(buf,count,datatype,dest,tag,comm);
    // MPI_Recv(buf,count,datatype,source,tag,comm,status);
    // MPI_Sendrecv(
    //     send_buffer, count, MPI_DOUBLE, neighbor, tag,
    //     recv_buffer, count, MPI_DOUBLE, neighbor, tag,
    //     MPI_COMM_WORLD, MPI_STATUS_IGNORE
    // );

    if(!side_x_start){
        buff_x0 = new double[ny_nz];
        size_t idx = 0;
        for (size_t i = 0; i < ny_nz; i++){
            buff_x0[i] = u[idx];
            idx+=nx;
        }
        // отправляем соседу по -x 
        int dest = rank - 1;
        // MPI_Send(buff_x0, ny_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD);
        // принимаем от того же соседа
        get_buff_x0 = new double[ny_nz];
        // MPI_Status status;
        // MPI_Recv(get_buff_x0, ny_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(
            buff_x0, ny_nz, MPI_DOUBLE, dest, nt,
            get_buff_x0, ny_nz, MPI_DOUBLE, dest, nt,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }
    if(!side_x_end){
        buff_xn = new double[ny_nz];
        size_t idx = nx-1;
        for (size_t i = 0; i < ny_nz; i++){
            buff_xn[i] = u[idx];
            idx+=nx;
        }
        // отправляем соседу по +x 
        int dest = rank + 1;
        // MPI_Send(buff_xn, ny_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD);
        // принимаем от того же соседа
        get_buff_xn = new double[ny_nz];
        // MPI_Status status;
        // MPI_Recv(get_buff_xn, ny_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(
            buff_xn, ny_nz, MPI_DOUBLE, dest, nt,
            get_buff_xn, ny_nz, MPI_DOUBLE, dest, nt,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }

    size_t nxny_min_nx = nx_ny - nx;
    if(!side_y_start){
        buff_y0 = new double[nx_nz];
        size_t idx = 0;
        for (size_t i = 0; i < nx_nz; i++){
            buff_y0[i] = u[idx];
            idx++;
            if(idx%nx ==0) idx+=nxny_min_nx;
        }
        // отправляем соседу по -y 
        int dest = rank - mult3part.a0;
        // MPI_Send(buff_y0, nx_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD);
        // принимаем от того же соседа
        get_buff_y0 = new double[nx_nz];
        // MPI_Status status;
        // MPI_Recv(get_buff_y0, nx_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(
            buff_y0, nx_nz, MPI_DOUBLE, dest, nt,
            get_buff_y0, nx_nz, MPI_DOUBLE, dest, nt,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }
    if(!side_y_end){
        buff_yn = new double[nx_nz];
        size_t idx = nx_ny-nx;
        for (size_t i = 0; i < nx_nz; i++){
            buff_yn[i] = u[idx];
            idx++;
            if(idx%nx==0) idx+=nxny_min_nx;
        }
        // отправляем соседу по +y 
        int dest = rank + mult3part.a0;
        // MPI_Send(buff_yn, nx_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD);
        // принимаем от того же соседа
        get_buff_yn = new double[nx_nz];
        // MPI_Status status;
        // MPI_Recv(get_buff_yn, nx_nz, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(
            buff_yn, nx_nz, MPI_DOUBLE, dest, nt,
            get_buff_yn, nx_nz, MPI_DOUBLE, dest, nt,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }


    if(!side_z_start){
        buff_z0 = new double[nx_ny];
        size_t idx = 0;
        for (size_t i = 0; i < nx_ny; i++){
            buff_z0[i] = u[idx];
            idx++;
        }
        // отправляем соседу по -z
        int dest = rank - mult3part.a0*mult3part.a1;
        // MPI_Send(buff_z0, nx_ny, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD);
        // принимаем от того же соседа
        get_buff_z0 = new double[nx_ny];
        // MPI_Status status;
        // MPI_Recv(get_buff_z0, nx_ny, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(
            buff_z0, nx_ny, MPI_DOUBLE, dest, nt,
            get_buff_z0, nx_ny, MPI_DOUBLE, dest, nt,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }
    if(!side_z_end){
        buff_zn = new double[nx_ny];
        size_t idx = nx_ny*(nz-1);
        for (size_t i = 0; i < nx_ny; i++){
            buff_zn[i] = u[idx];
            idx++;
        }
        // отправляем соседу по +z
        int dest = rank + mult3part.a0*mult3part.a1;
        // MPI_Send(buff_zn, nx_ny, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD);
        // принимаем от того же соседа
        get_buff_zn = new double[nx_ny];
        // MPI_Status status;
        // MPI_Recv(get_buff_zn, nx_ny, MPI_DOUBLE, dest, nt, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(
            buff_zn, nx_ny, MPI_DOUBLE, dest, nt,
            get_buff_zn, nx_ny, MPI_DOUBLE, dest, nt,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
    }

}

ResidueStats computeResidue(
    double* u, double* analyt, double* L, double* h, double t0,
    double x_start, double y_start, double z_start,
    int* nN 
){
    double residue = 0;
    double minim = 999.9;
    double maxim = 0.0;

    // Считаем аналитическое решение 
    findInintialConditional(
        analyt, L, h, t0,
        x_start, y_start, z_start,
        nN // размеры каждого направления из {x,y,z}
    );

    // Считаем ошибку в каждой точке для графика
    for (size_t i = 0; i < nN[0]*nN[1]*nN[2]; i++){
        analyt[i] = std::abs(u[i]-analyt[i]);
        residue+=analyt[i];
        if(analyt[i]>maxim) maxim = analyt[i];
        if(analyt[i]<minim) minim = analyt[i];
    }

    ResidueStats result{residue,minim,maxim};
    return result;
}

void saveGridBinary(
    const double* data,
    const int* nxyz,
    int ti,
    int rank, int size,
    int nL,
    const std::string& label
){
    std::string filename =
        "output_mpi/MPI"+std::to_string(size)+"_"+ label + "_L" + std::to_string(nL) +
        "_ti" + std::to_string(ti) +
        "_rank" + std::to_string(rank) + ".bin";

    std::ofstream file(filename, std::ios::binary);

    size_t count = (size_t)nxyz[0] * nxyz[1] * nxyz[2];

    file.write(
        reinterpret_cast<const char*>(data),
        count * sizeof(double)
    );
}

int main(int argc, char **argv){
    
    MPI_Init(&argc,&argv);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // номер конкретного потока 
    MPI_Comm_size(MPI_COMM_WORLD, &size); // число количеста переданных потоков
    
    // разобъем массив так, что бы было максимальное количество элементов за 1 раз обрабатывалась параллельно. 
    // если у нас массив K*N*N*N, и p MPI процессов, то за раз можно сделать не более p квадратов окватывающее N*N*h где h сторона куба считающейся как sqrt(p)
    // но если у sqrt(p) не целое
    // делаем статическую реализацию mpi (каждый процесс привязан к геометрической области) иначе нужен будет планировщик 
    Tres mult3part = get_three_del(size); 
    if (rank==0) std::cout << "Mul1 " << mult3part.a0 << "\tMul2 " << mult3part.a1 << "\tMul3 " << mult3part.a2 << std::endl;

    // базовые данные
    int N_all[3] = {128, 256, 512};
    // int N_all[1] = {128};
    double L_all[2] = {1.0, pi};
    // double L_all[1] = {1.0};
    int K = 20;
    // int K = 100;
    // bool write_file = true;
    bool write_file = false;
    
    // данные кэш линии
    int cache_line_bytes = 64;
    int double_bytes = sizeof(double); // double - 8 bytes, float - 4 bytes
    int amount_element_at_cache_line = cache_line_bytes/double_bytes;  
    // std::cout<<"am_el_cach:"<<amount_element_at_cache_line<<"\tsizeof:"<<double_bytes<<"\t";
    bool is_unix = true;
    
    // std::cout<<sizeof(N_all)/sizeof(int)<<"\t"<<sizeof(N_all)<<"\t"<<sizeof(int)<<"\n"; 
    // проходим по всем размерам сетки
    for(int nN=0; nN<sizeof(N_all)/sizeof(int); nN++) for(int nL=0; nL<sizeof(L_all)/sizeof(double); nL++){
        timespec t_compute_temp0, t_compute_temp1;  double t_compute_all=0; 
        timespec t_eps_temp0, t_eps_temp1;          double t_eps_all=0; 
        timespec t_file_temp0, t_file_temp1;        double t_file_all=0;    
        timespec t_start,t_end;
        clock_gettime(CLOCK_MONOTONIC, &t_start);
        
        clock_gettime(CLOCK_MONOTONIC, &t_compute_temp0);

        size_t N = N_all[nN];
        double L[3]={L_all[nL], L_all[nL], L_all[nL]};
        double h[3];
        for(int i=0;i<3;i++) h[i]=L[i]/(double)(N-1);        
        double h_t = compute_ht(&h[0],3,true,0.8);

        double residue = 0, minimum, maximum;
        
        
        // проверяем что все вмещается в кэш линию и смотрим
        // auto find_size_side = [](int amount_cacheline, int mult3part, int N) ->int {
        int (*find_size_side)(int, int, int) = [](int amount_cacheline, int mult3part, int N) ->int {
            int nx = N/mult3part;
            // int glob_residue = N%mult3part;
            int residue = nx%amount_cacheline;
            int add_to_cline=(amount_cacheline-residue);
            if(residue !=0 && mult3part>1) nx = nx + add_to_cline;
            if(N-(mult3part-1)*nx <= 0/*residue*(mult3part-1)*/) nx-=amount_cacheline;
            // в последнем блоке могут быть значения не помещающиеся ровно в линию кэша (но тогда будет больше проблем) или проблема появиться что последний блок будет иметь значительно большое элементов (когда относительно маленький массив и много потоков, что каждый блок имеет сторону размера кэшлинии)
            return nx;
        };
        
        int nx = find_size_side(amount_element_at_cache_line, mult3part.a0, N);
        int ny = find_size_side(amount_element_at_cache_line, mult3part.a1, N);
        int nz = find_size_side(amount_element_at_cache_line, mult3part.a2, N);
        int nxyz[3] = {nx,ny,nz};
        // if (rank==0) std::cout<<"N:"<<N<<"\n"<<nx<<"\t"<<ny<<"\t"<<nz<<"\n";
         

        // выравниваем кэш линии в зависимости от системы и создаем массивы
        // size_t NNNK = (size_t)N*N*N*K;
        size_t NNNK = (size_t)1;  
        // временные данные для поиска общего количества элементов 
        int a1_mult_a2 = mult3part.a0*mult3part.a1;
        int a1_mult_a2_mult_a3 = a1_mult_a2*mult3part.a2;
        int temp_a1a2_min_a1  = a1_mult_a2 - mult3part.a0;
        int temp_a1a2a3_min_a1a2  = a1_mult_a2_mult_a3 - a1_mult_a2;
        // номер по оси в зависимсти от номера ранка 
        /*
        nx - количество элементов по оси
        mult3part - количество блоков MPI по оси
        */
        int num_rank_x = rank%mult3part.a0;
        int num_rank_y = (rank / mult3part.a0) % mult3part.a1;
        int num_rank_z = rank / a1_mult_a2;
        int num_rank[3] = {num_rank_x, num_rank_y, num_rank_z};
        // поиск размера массива каждого массива 
        if((rank+1)%mult3part.a0==0)            NNNK*=(size_t)(N-(mult3part.a0-1)*nx); else NNNK*=(size_t)nx;
        if(rank%a1_mult_a2>=temp_a1a2_min_a1)        NNNK*=(size_t)(N-(mult3part.a1-1)*ny); else NNNK*=(size_t)ny;
        if(rank%a1_mult_a2_mult_a3>=temp_a1a2a3_min_a1a2)    NNNK*=(size_t)(N-(mult3part.a2-1)*nz); else NNNK*=(size_t)nz;
        size_t NNN = NNNK;
        NNNK = NNNK*3; // Минимальное количество шагов необходимое для расчета это 3 в данной разностной схеме

        size_t total_bytes = NNNK * sizeof(double);
        size_t CACHE_LINE = (size_t)cache_line_bytes;
        double* output_grid = nullptr;
        double* analyt_grid = nullptr;
        // ставим ровно по кэш-линии в зависимости от системы
        // #if is_unix
            // POSIX-путь
            void* raw = nullptr;
            void* raw2 = nullptr;
            if (posix_memalign(&raw, CACHE_LINE, total_bytes) != 0) throw std::bad_alloc();
            if (posix_memalign(&raw2, CACHE_LINE, total_bytes/3) != 0) throw std::bad_alloc();
            
            output_grid = static_cast<double*>(raw);
            analyt_grid = static_cast<double*>(raw2);
        // #else // подразумевается windows
        //     output_grid = static_cast<double*>(_aligned_malloc(total_bytes, CACHE_LINE));
        //     analyt_grid = static_cast<double*>(_aligned_malloc(total_bytes/3, CACHE_LINE));
        //     if (!output_grid) throw std::bad_alloc();
        //     if (!analyt_grid) throw std::bad_alloc();
        // #endif

        // std::cout<<rank<<" rank\tN="<<N<<"\ttotal_bytes="<<total_bytes<<"\tNNNK="<<NNNK<<std::endl;
        double x_start = (double)num_rank_x*nx*h[0], y_start = (double)num_rank_y*ny*h[1], z_start = (double)num_rank_z*nz*h[2];
        findInintialConditional(
            output_grid, &L[0], &h[0], 0.0, 
            x_start, y_start, z_start, 
            &nxyz[0]
        );
        /*
        double comput_analytic(double t, double* xyz, double* L){
            double a = std::sqrt(4/(L[0]*L[0])+1/(L[1]*L[1])+4/(L[2]*L[2])) * pi;
            double u_anlit = std::sin(2*pi*xyz[0]/L[0])*std::sin(pi*xyz[1]/L[1]+pi)*std::sin(2*pi*xyz[2]/L[2]+2*pi)*std::cos(a*t+pi);
            return u_anlit;
        }
        size_t idx = 0;
        double xyz[3] = {((double)num_rank_x*nx)*h[0], ((double)num_rank_y*ny)*h[1], ((double)num_rank_z*nz)*h[2]};
        for (size_t zi = 0; zi < nz; zi++) {
            xyz[1] = ((double)num_rank_y*ny)*h[1];
            for (size_t yi = 0; yi < ny; yi++) {
                xyz[0] = ((double)num_rank_x*nx)*h[0];
                for (int xi=0;xi<nx;xi++){
                    analyt_grid[idx] = comput_analytic(0.0, &xyz[0], &L[0]);
                    idx++;
        xyz[0] += h[0];}xyz[1] += h[1];}xyz[2] += h[2];}
        double residual = 0;
        for (size_t i = 0; i < NNNK; i++){
            residual+=std::abs(analyt_grid[i]-output_grid[i]);
        }
        std::cout<<"rank:"<<rank<<"\tres="<<residual<<"\n";
        */
        
        // отправляем соседям гала-слои предворительно собрав их в буферы
        double* buff_x0 = nullptr; double* buff_xn = nullptr; 
        double* buff_y0 = nullptr; double* buff_yn = nullptr; 
        double* buff_z0 = nullptr; double* buff_zn = nullptr;
        // и буфферы для принятия значений
        double* get_buff_x0 = nullptr; double* get_buff_xn = nullptr; 
        double* get_buff_y0 = nullptr; double* get_buff_yn = nullptr; 
        double* get_buff_z0 = nullptr; double* get_buff_zn = nullptr;
        // функция которая отправляет и принимает от других процессов гала-области
        workWithBuffers(
            output_grid, // рассчитанная область на отправку
            // отправляем соседям гала-слои предворительно собрав их в буферы
            buff_x0, buff_xn, 
            buff_y0, buff_yn, 
            buff_z0, buff_zn,
            // и буфферы для принятия значений
            get_buff_x0, get_buff_xn, 
            get_buff_y0, get_buff_yn, 
            get_buff_z0, get_buff_zn,

            &nxyz[0], // {nx,ny,nz} - количество элементов в блоке
            &num_rank[0], // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
            rank,
            mult3part, // общее количество блоков по каждой оси
            NNNK,
            0 // номер шага будем использовать как тэг
        );

        
        // Считаем отдельно второй шаг тут u не нужно, но функция требует (но использовать для расчетов не должна) 
        computeNextStep(
            output_grid, output_grid, (output_grid+NNN),
            &nxyz[0], // {nx,ny,nz} - количество элементов в блоке
            &num_rank[0], // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
            mult3part, // общее количество блоков по каждой оси
            get_buff_x0, get_buff_xn, get_buff_y0, get_buff_yn, get_buff_z0, get_buff_zn, // гала слои от других MPI процессов, если их нет то используем nullptr
            &h[0], &L[0], h_t, NNNK,
            /*is_second_step = */true
        );
        // функция которая отправляет и принимает от других процессов гала-области
        workWithBuffers(
            (output_grid+NNN), // рассчитанная область на отправку
            // отправляем соседям гала-слои предворительно собрав их в буферы
            buff_x0, buff_xn, buff_y0, buff_yn, buff_z0, buff_zn,
            get_buff_x0, get_buff_xn, get_buff_y0, get_buff_yn, get_buff_z0, get_buff_zn,
            &nxyz[0], // {nx,ny,nz} - количество элементов в блоке
            &num_rank[0], // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
            rank, mult3part, // общее количество блоков по каждой оси
            NNNK, 1 // номер шага будем использовать как тэг
        );

        clock_gettime(CLOCK_MONOTONIC, &t_compute_temp1);
        t_compute_all += elapsed_seconds(t_compute_temp0,t_compute_temp1);

        clock_gettime(CLOCK_MONOTONIC, &t_eps_temp0);

        // Считаем ошибку
        ResidueStats res_stat = computeResidue(
            (output_grid+NNN), analyt_grid, L, h, h_t, // t0 = h_t*ti = h_t*1 = h_t
            x_start, y_start, z_start,
            &nxyz[0] 
        );
        residue+=res_stat.sum;
        minimum =res_stat.min;
        maximum =res_stat.max;

        clock_gettime(CLOCK_MONOTONIC, &t_eps_temp1);
        t_eps_all += elapsed_seconds(t_eps_temp0,t_eps_temp1);

        
        if(N==128 && write_file){
            clock_gettime(CLOCK_MONOTONIC, &t_file_temp0);

            saveGridBinary(output_grid,nxyz,0,rank,size,nL,"result");
            saveGridBinary(output_grid + NNN,nxyz,1,rank,size,nL,"result");
            saveGridBinary(analyt_grid,nxyz,1,rank,size,nL,"eps");

            clock_gettime(CLOCK_MONOTONIC, &t_file_temp1);
            t_file_all += elapsed_seconds(t_file_temp0,t_file_temp1);
        }
        
        

        // Теперь мы можем идти по циклу по времени 
        for(int ti=2;ti<K;ti++){
            clock_gettime(CLOCK_MONOTONIC, &t_compute_temp0);
            // у нас в output_grid 3 блока и мы будем самый старый затирать новыми значениями 
            computeNextStep(
                (output_grid+NNN*((ti+1)%3)), (output_grid+NNN*((ti+2)%3)), (output_grid+NNN*(ti%3)),
                &nxyz[0], // {nx,ny,nz} - количество элементов в блоке
                &num_rank[0], // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
                mult3part, // общее количество блоков по каждой оси
                get_buff_x0, get_buff_xn, get_buff_y0, get_buff_yn, get_buff_z0, get_buff_zn, // гала слои от других MPI процессов, если их нет то используем nullptr
                &h[0], &L[0], h_t, NNNK,
                /*is_second_step = */ false
            );
            workWithBuffers(
                (output_grid+NNN*(ti%3)), // рассчитанная область на отправку
                // отправляем соседям гала-слои предворительно собрав их в буферы
                buff_x0, buff_xn, buff_y0, buff_yn, buff_z0, buff_zn,
                get_buff_x0, get_buff_xn, get_buff_y0, get_buff_yn, get_buff_z0, get_buff_zn,
                &nxyz[0], // {nx,ny,nz} - количество элементов в блоке
                &num_rank[0], // rank - превязанный к конкретной области в 3d в виде 3хмерных координат блока
                rank, mult3part, // общее количество блоков по каждой оси
                NNNK, ti // номер шага будем использовать как тэг
            );

            clock_gettime(CLOCK_MONOTONIC, &t_compute_temp1);
            t_compute_all += elapsed_seconds(t_compute_temp0,t_compute_temp1);
            
            clock_gettime(CLOCK_MONOTONIC, &t_eps_temp0);
            res_stat = computeResidue(
                (output_grid+NNN*(ti%3)), analyt_grid, L, h, h_t*ti, // t0 = h_t*ti = h_t*1 = h_t
                x_start, y_start, z_start,
                &nxyz[0] 
            );
            residue+=res_stat.sum;
            if(minimum>res_stat.min) minimum = res_stat.min;
            if(maximum<res_stat.max) maximum =res_stat.max;
            clock_gettime(CLOCK_MONOTONIC, &t_eps_temp1);
            t_eps_all += elapsed_seconds(t_eps_temp0,t_eps_temp1);
            

            if(N==128 && write_file){
                clock_gettime(CLOCK_MONOTONIC, &t_file_temp0);

                saveGridBinary((output_grid+NNN*(ti%3)),nxyz,ti,rank,size,nL,"result");
                saveGridBinary(analyt_grid,nxyz,ti,rank,size,nL,"eps");

                clock_gettime(CLOCK_MONOTONIC, &t_file_temp1);
                t_file_all += elapsed_seconds(t_file_temp0,t_file_temp1);
            }
            
        }

        // std::cout<<rank<<" rank\tall residue="<<residue<<"\tavg reside="<<residue/(NNN*(K-1))<<"\n";
        double total_residue = 0.0, glob_min, glob_max;
        MPI_Reduce(&residue,&total_residue,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
        MPI_Reduce(&minimum,&glob_min,     1,MPI_DOUBLE,MPI_MIN,0,MPI_COMM_WORLD);
        MPI_Reduce(&maximum,&glob_max,     1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

        if (rank == 0) {
            std::cout << "["<<N<<"], L="<<L[0]<<
                "\nTotal residue = " << total_residue <<"\tavg reside="<<total_residue/(N*N*N*(K-1))<<
                "\nTotal minimum = " << glob_min <<"\tTotal maximum = "<<glob_max<< std::endl;
        }

        // что бы не было утечек память проверяем что все буфферы пустые
        if(buff_x0!=nullptr){delete[] buff_x0; buff_x0=nullptr;} if(buff_xn!=nullptr){delete[] buff_xn; buff_xn=nullptr;}
        if(buff_y0!=nullptr){delete[] buff_y0; buff_y0=nullptr;} if(buff_yn!=nullptr){delete[] buff_yn; buff_yn=nullptr;}
        if(buff_z0!=nullptr){delete[] buff_z0; buff_z0=nullptr;} if(buff_zn!=nullptr){delete[] buff_zn; buff_zn=nullptr;}
        // И тоже самое для буфферов в которые записываем
        if(get_buff_x0!=nullptr){delete[] get_buff_x0; get_buff_x0=nullptr;} if(get_buff_xn!=nullptr){delete[] get_buff_xn; get_buff_xn=nullptr;}
        if(get_buff_y0!=nullptr){delete[] get_buff_y0; get_buff_y0=nullptr;} if(get_buff_yn!=nullptr){delete[] get_buff_yn; get_buff_yn=nullptr;}
        if(get_buff_z0!=nullptr){delete[] get_buff_z0; get_buff_z0=nullptr;} if(get_buff_zn!=nullptr){delete[] get_buff_zn; get_buff_zn=nullptr;}

        // очищаем память
        // #if is_unix
            std::free(output_grid);
            std::free(analyt_grid);
        // #else // подразумевается windows
        //    _aligned_free(output_grid);
        //    _aligned_free(analyt_grid);
        // #endif
        
        clock_gettime(CLOCK_MONOTONIC, &t_end);

        double full_time = elapsed_seconds(t_start,t_end);
        std::cout<<rank<<" rank, ["<<N<<"], L="<<L[0]<<"  all_time="<<full_time<<
            "  comput_time="<<t_compute_all<<"  eps_time="<<t_eps_all<<
            "  file_time="<<t_file_all<<"\n";
    }
    


    // 4. Завершение работы MPI
    MPI_Finalize();

    return 0;
}

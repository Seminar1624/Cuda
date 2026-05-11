%%writefile matrix_mul.cu

#include <iostream>
using namespace std;

#define N 3

__global__ void matrixMultiply(int *a, int *b, int *c)
{
    int row = threadIdx.y;
    int col = threadIdx.x;

    int sum = 0;

    for(int k = 0; k < N; k++)
    {
        sum += a[row * N + k] * b[k * N + col];
    }

    c[row * N + col] = sum;
}

int main()
{
    int a[N][N] = {
        {1,2,3},
        {4,5,6},
        {7,8,9}
    };

    int b[N][N] = {
        {1,0,0},
        {0,1,0},
        {0,0,1}
    };

    int c[N][N];

    int *d_a, *d_b, *d_c;

    int size = N * N * sizeof(int);

    // Allocate GPU memory
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    // Copy matrices to GPU
    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    // Define thread block
    dim3 threads(N, N);

    // Launch kernel
    matrixMultiply<<<1, threads>>>(d_a, d_b, d_c);

    // Copy result back
    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    // Print result
    cout << "Matrix Multiplication Result:" << endl;

    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
        {
            cout << c[i][j] << " ";
        }
        cout << endl;
    }

    // Free memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}


// !nvcc matrix_mul.cu -o matrix_mul
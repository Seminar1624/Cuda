%%writefile vector_add.cu

#include <iostream>
using namespace std;

__global__ void vectorAdd(int *a, int *b, int *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < n)
    {
        c[i] = a[i] + b[i];
    }
}

int main()
{
    int n = 100000;

    int *a, *b, *c;
    int *d_a, *d_b, *d_c;

    int size = n * sizeof(int);

    // Allocate host memory
    a = new int[n];
    b = new int[n];
    c = new int[n];

    // Initialize vectors
    for(int i = 0; i < n; i++)
    {
        a[i] = i;
        b[i] = i * 2;
    }

    // Allocate device memory
    cudaMalloc((void**)&d_a, size);
    cudaMalloc((void**)&d_b, size);
    cudaMalloc((void**)&d_c, size);

    // Copy data from host to device
    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    // Launch kernel
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);

    // Copy result back
    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    // Print first 10 results
    cout << "Vector Addition Result:" << endl;

    for(int i = 0; i < 10; i++)
    {
        cout << a[i] << " + " << b[i] << " = " << c[i] << endl;
    }

    // Free memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    delete[] a;
    delete[] b;
    delete[] c;

    return 0;
}


// !nvcc vector_add.cu -o vector_add
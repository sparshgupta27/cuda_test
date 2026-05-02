#include <bits/stdc++.h>
using namespace std;

int main()
{
    int n = 5'000'000; // 5M ticks

    vector<float> price(n), mean(n), z(n);

    // generate fake price data
    for (int i = 0; i < n; i++)
        price[i] = rand() % 1000;

    int window = 50;

    auto start = chrono::high_resolution_clock::now();

    for (int i = window; i < n; i++)
    {
        float sum = 0;
        for (int j = i - window; j < i; j++)
            sum += price[j];

        mean[i] = sum / window;
        z[i] = price[i] - mean[i];
    }

    auto end = chrono::high_resolution_clock::now();

    cout << "CPU Time: "
         << chrono::duration<double>(end - start).count()
         << " sec\n";
}

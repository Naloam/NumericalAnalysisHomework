#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <algorithm>
#include <windows.h>
#include <io.h>
#include <fcntl.h>

using namespace std;

static constexpr int FIXED_PREC = 10;  // 满足 1e-9 级别显示精度
static constexpr int SCI_PREC = 12;    // 科学计数法有效数字

struct DataPoint {
    double time;
    double height;
    bool is_missing;
};

void printSeparator(const wstring& title = L"") {
    wcout << L"\n" << wstring(70, L'=') << endl;
    if (!title.empty()) {
        wcout << title << endl;
        wcout << wstring(70, L'=') << endl;
    }
}

// ======================== Part 1 ========================

vector<DataPoint> readCSV(const string& filename) { // 读取 CSV 文件
    vector<DataPoint> data;
    
    wcout << L"读取内置数据..." << endl;
    vector<double> times = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
    vector<double> heights = {320.50, 374.80, 419.20, 455.60, 479.10, 494.50, 
                               0, 0, 0, 
                               455.80, 419.50, 376.20, 319.80, 256.40, 178.90};
    for (int i = 0; i < 15; i++) {
        DataPoint dp;
        dp.time = times[i];
        dp.height = heights[i];
        dp.is_missing = (i >= 6 && i <= 8);
        data.push_back(dp);
    }
    return data;
}

// Lagrange 插值
double lagrangeInterpolation(const vector<double>& x_points, 
                             const vector<double>& y_points, 
                             double x) {
    int n = x_points.size();
    double result = 0.0;
    
    for (int i = 0; i < n; i++) {
        double Li = 1.0;
        for (int j = 0; j < n; j++) {
            if (i != j) {
                Li *= (x - x_points[j]) / (x_points[i] - x_points[j]);
            }
        }
        result += y_points[i] * Li;
    }
    
    return result;
}

vector<double> newtonDividedDifference(const vector<double>& x_points, 
                                        const vector<double>& y_points) {
    int n = x_points.size();
    vector<double> coef = y_points;
    
    for (int j = 1; j < n; j++) {
        for (int i = n - 1; i >= j; i--) {
            coef[i] = (coef[i] - coef[i-1]) / (x_points[i] - x_points[i-j]);
        }
    }
    
    return coef;
}

// Newton 插值
double newtonInterpolation(const vector<double>& x_points, 
                           const vector<double>& y_points, 
                           double x) {
    vector<double> coef = newtonDividedDifference(x_points, y_points);
    int n = x_points.size();
    
    double result = coef[n-1];
    for (int i = n - 2; i >= 0; i--) {
        result = result * (x - x_points[i]) + coef[i];
    }
    
    return result;
}

void recoverMissingData(vector<DataPoint>& data) {
    printSeparator(L"第一部分：数据恢复（插值）");
    
    vector<double> known_t = {4.0, 5.0, 9.0, 10.0};
    vector<double> known_h = {data[4].height, data[5].height, 
                              data[9].height, data[10].height};
    
    wcout << L"\n已知数据点：" << endl;
    for (int i = 0; i < 4; i++) {
          wcout << L"  t = " << fixed << setprecision(FIXED_PREC) << known_t[i]
              << L" s, h = " << setprecision(FIXED_PREC) << known_h[i] << L" m" << endl;
    }
    
    // 计算缺失数据点
    vector<double> missing_t = {6.0, 7.0, 8.0};
    
    wcout << L"\n插值恢复缺失数据（拉格朗日/牛顿对照）：" << endl;
    for (double t : missing_t) {
        double h_lagrange = lagrangeInterpolation(known_t, known_h, t);
        double h_newton = newtonInterpolation(known_t, known_h, t);
        
          wcout << L"  t = " << fixed << setprecision(FIXED_PREC) << t
              << L" s: 拉格朗日 h = " << setprecision(FIXED_PREC) << h_lagrange
              << L" m, 牛顿 h = " << h_newton << L" m" << endl;
        
        int idx = (int)t;
        data[idx].height = h_lagrange;
        data[idx].is_missing = false;
    }
    
    wcout << L"\n恢复后的完整数据：" << endl;
    for (const auto& dp : data) {
        wcout << L"  t = " << fixed << setprecision(FIXED_PREC) << dp.time
              << L" s, h = " << setprecision(FIXED_PREC) << dp.height << L" m";
        if (dp.time >= 6.0 && dp.time <= 8.0) {
            wcout << L"（恢复）";
        }
        wcout << endl;
    }
}

// ======================== Part 2 ========================

// 高斯消元法求解线性方程组
vector<double> gaussElimination(vector<vector<double>> A, vector<double> b) {
    int n = b.size();
    
    vector<vector<double>> aug(n, vector<double>(n + 1));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aug[i][j] = A[i][j];
        }
        aug[i][n] = b[i];
    }
    
    // 快排
    for (int col = 0; col < n; col++) {
        int max_row = col;
        for (int row = col + 1; row < n; row++) {
            if (abs(aug[row][col]) > abs(aug[max_row][col])) {
                max_row = row;
            }
        }
        swap(aug[col], aug[max_row]);
        
        for (int row = col + 1; row < n; row++) {
            if (aug[col][col] != 0) {
                double factor = aug[row][col] / aug[col][col];
                for (int j = col; j <= n; j++) {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }
    }
    
    // 回代
    vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; i--) {
        x[i] = aug[i][n];
        for (int j = i + 1; j < n; j++) {
            x[i] -= aug[i][j] * x[j];
        }
        if (aug[i][i] != 0) {
            x[i] /= aug[i][i];
        }
    }
    
    return x;
}

// 多项式回归
vector<double> polynomialRegression(const vector<double>& x_data, 
                                     const vector<double>& y_data, 
                                     int degree) {
    int n = x_data.size();
    int m = degree + 1;
    
    // 建立 X^T * X 矩阵
    vector<vector<double>> XTX(m, vector<double>(m, 0.0));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            for (int k = 0; k < n; k++) {
                XTX[i][j] += pow(x_data[k], i + j);
            }
        }
    }
    
    // 建立 X^T * y 向量
    vector<double> XTy(m, 0.0);
    for (int i = 0; i < m; i++) {
        for (int k = 0; k < n; k++) {
            XTy[i] += pow(x_data[k], i) * y_data[k];
        }
    }
    
    return gaussElimination(XTX, XTy);
}

// 估计多项式在x点的值
double evaluatePolynomial(const vector<double>& coeffs, double x) {
    double result = 0.0;
    for (int i = 0; i < (int)coeffs.size(); i++) {
        result += coeffs[i] * pow(x, i);
    }
    return result;
}

// 计算MSE和RMSE
pair<double, double> calculateMSE_RMSE(const vector<double>& x_data, 
                                        const vector<double>& y_data, 
                                        const vector<double>& coeffs) {
    int n = x_data.size();
    double mse = 0.0;
    for (int i = 0; i < n; i++) {
        double y_pred = evaluatePolynomial(coeffs, x_data[i]);
        mse += pow(y_data[i] - y_pred, 2);
    }
    mse /= n;
    double rmse = sqrt(mse);
    return {mse, rmse};
}

// 模型拟合
vector<double> modelFitting(const vector<DataPoint>& data) {
    printSeparator(L"第二部分：模型构建与回归");
    
    vector<double> time_data, height_data;
    for (const auto& dp : data) {
        time_data.push_back(dp.time);
        height_data.push_back(dp.height);
    }
    
    // Linear fit
    vector<double> linear_coeffs = polynomialRegression(time_data, height_data, 1);
    auto [linear_mse, linear_rmse] = calculateMSE_RMSE(time_data, height_data, linear_coeffs);
    
        wcout << L"\n1) 线性拟合：" << endl;
        wcout << L"   h(t) = " << fixed << setprecision(SCI_PREC) << linear_coeffs[1]
            << L" * t + " << linear_coeffs[0] << endl;
        wcout << L"   MSE  = " << linear_mse << endl;
        wcout << L"   RMSE = " << linear_rmse << endl;
    
    // Quadratic fit
    vector<double> quadratic_coeffs = polynomialRegression(time_data, height_data, 2);
    auto [quadratic_mse, quadratic_rmse] = calculateMSE_RMSE(time_data, height_data, quadratic_coeffs);
    
        wcout << L"\n2) 二次拟合：" << endl;
        wcout << L"   h(t) = " << fixed << setprecision(SCI_PREC) << quadratic_coeffs[2]
            << L" * t^2 + " << quadratic_coeffs[1] << L" * t + " << quadratic_coeffs[0] << endl;
        wcout << L"   MSE  = " << quadratic_mse << endl;
        wcout << L"   RMSE = " << quadratic_rmse << endl;
    
    // Model comparison
        wcout << L"\n3) 误差对比：" << endl;
        wcout << L"   线性 RMSE = " << linear_rmse << endl;
        wcout << L"   二次 RMSE = " << quadratic_rmse << endl;
        wcout << L"   RMSE 改善(%) = " << fixed << setprecision(SCI_PREC)
            << (linear_rmse - quadratic_rmse) / linear_rmse * 100 << endl;

        wcout << L"\n4) 最终采用（二次拟合）：" << endl;
        wcout << L"   h(t) = " << fixed << setprecision(SCI_PREC) << quadratic_coeffs[2]
            << L" * t^2 + " << quadratic_coeffs[1] << L" * t + " << quadratic_coeffs[0] << endl;
    
    return quadratic_coeffs;
}

// ======================== Part 3 ========================

double hDerivative(const vector<double>& coeffs, double t) {
    return coeffs[1] + 2 * coeffs[2] * t;
}

// Newton 迭代
pair<double, int> newtonMethod(const vector<double>& coeffs, double x0, 
                                double tol = 1e-8, int max_iter = 100) {
    double x = x0;
    
        wcout << L"\n牛顿迭代过程：" << endl;
        wcout << left << setw(10) << L"k" << setw(22) << L"t"
            << setw(22) << L"h(t)" << setw(15) << L"h'(t)'" << endl;
        wcout << wstring(70, L'-') << endl;
    
    for (int i = 0; i < max_iter; i++) {
        double fx = evaluatePolynomial(coeffs, x);
        double dfx = hDerivative(coeffs, x);
        
          wcout << left << setw(10) << i << fixed << setprecision(FIXED_PREC)
              << setw(22) << x << setw(22) << fx
              << setprecision(FIXED_PREC) << setw(15) << dfx << endl;
        
        if (abs(fx) < tol) {
            wcout << L"\n收敛：迭代次数 = " << i << endl;
            return {x, i};
        }
        
        if (abs(dfx) < 1e-12) {
            wcout << L"警告：导数接近 0" << endl;
            break;
        }
        
        x = x - fx / dfx;
    }
    
    wcout << L"\n达到最大迭代次数 = " << max_iter << endl;
    return {x, max_iter};
}

// 割线法
pair<double, int> secantMethod(const vector<double>& coeffs, double x0, double x1,
                                double tol = 1e-8, int max_iter = 100) {
    wcout << L"\n割线法迭代过程：" << endl;
    wcout << left << setw(10) << L"k" << setw(22) << L"t"
          << setw(22) << L"h(t)" << endl;
    wcout << wstring(55, L'-') << endl;
    
    double f0 = evaluatePolynomial(coeffs, x0);
    double f1 = evaluatePolynomial(coeffs, x1);
    
    for (int i = 0; i < max_iter; i++) {
          wcout << left << setw(10) << i << fixed << setprecision(10)
              << setw(22) << x1 << setw(22) << f1 << endl;
        
        if (abs(f1) < tol) {
            wcout << L"\n收敛：迭代次数 = " << i << endl;
            return {x1, i};
        }
        
        if (abs(f1 - f0) < 1e-12) {
            wcout << L"警告：函数值差过小" << endl;
            break;
        }
        
        double x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
        x0 = x1;
        f0 = f1;
        x1 = x2;
        f1 = evaluatePolynomial(coeffs, x1);
    }
    
    wcout << L"\n达到最大迭代次数 = " << max_iter << endl;
    return {x1, max_iter};
}

// 落地时间预测
double predictLandingTime(const vector<double>& coeffs) {
    printSeparator(L"第三部分：落地时间预测（求解 h(t)=0）");
    
    double t0 = 14.0;
    auto [landing_time_newton, iter_newton] = newtonMethod(coeffs, t0);
    
        wcout << L"\n牛顿法结果：" << endl;
        wcout << L"   t = " << fixed << setprecision(FIXED_PREC) << landing_time_newton << endl;
        wcout << L"   h(t) = " << scientific << setprecision(SCI_PREC)
            << evaluatePolynomial(coeffs, landing_time_newton) << endl;
    
    auto [landing_time_secant, iter_secant] = secantMethod(coeffs, 13.0, 14.0);
    
        wcout << L"\n割线法结果：" << endl;
        wcout << L"   t = " << fixed << setprecision(FIXED_PREC) << landing_time_secant << endl;
        wcout << L"   h(t) = " << scientific << setprecision(SCI_PREC)
            << evaluatePolynomial(coeffs, landing_time_secant) << endl;
    
    return landing_time_newton;
}

// ======================== Part 4 ========================

// SOR 超松弛迭代法
pair<vector<double>, int> sorMethod(const vector<vector<double>>& A, 
                                     const vector<double>& b,
                                     double omega, 
                                     vector<double> x0,
                                     double tol = 1e-6, 
                                     int max_iter = 1000) {
    int n = b.size();
    vector<double> x = x0;
    
        wcout << L"\nSOR（超松弛迭代）过程：" << endl;
        wcout << L"ω = " << fixed << setprecision(FIXED_PREC) << omega << endl;
        wcout << L"x0 = (" << fixed << setprecision(FIXED_PREC) << x0[0] << L", " << x0[1] << L", " << x0[2] << L")" << endl;
        wcout << L"tol = " << scientific << setprecision(SCI_PREC) << tol << endl;
        wcout << fixed << L"\n" << left << setw(10) << L"k" << setw(16) << L"x1"
            << setw(16) << L"x2" << setw(16) << L"x3" << setw(15) << L"误差" << endl;
        wcout << wstring(73, L'-') << endl;
    
    for (int k = 0; k < max_iter; k++) {
        vector<double> x_old = x;
        
        for (int i = 0; i < n; i++) {
            double sigma = 0.0;
            for (int j = 0; j < n; j++) {
                if (j != i) {
                    sigma += A[i][j] * x[j];
                }
            }
            x[i] = (1 - omega) * x_old[i] + omega * (b[i] - sigma) / A[i][i];
        }
        
        double error = 0.0;
        for (int i = 0; i < n; i++) {
            error = max(error, abs(x[i] - x_old[i]));
        }
        
        if (k < 20 || k % 10 == 0 || error < tol) {
            wcout << left << setw(10) << k + 1 << fixed << setprecision(FIXED_PREC)
                << setw(16) << x[0] << setw(16) << x[1] << setw(16) << x[2]
                << scientific << setprecision(SCI_PREC) << setw(15) << error << endl;
        }
        
        if (error < tol) {
            wcout << L"\n收敛：迭代次数 = " << (k + 1) << endl;
            return {x, k + 1};
        }
    }
    
    wcout << L"\n达到最大迭代次数 = " << max_iter << endl;
    return {x, max_iter};
}

// 引擎推力解算
pair<vector<double>, int> solveThrustEquations() {
    printSeparator(L"第四部分：引擎推力解算（SOR）");
    
    wcout << L"\n线性方程组：" << endl;
    wcout << L"   4*x1 + 3*x2        = 24" << endl;
    wcout << L"   3*x1 + 4*x2 - x3   = 30" << endl;
    wcout << L"        - x2 + 4*x3   = -24" << endl;
    
    vector<vector<double>> A = {
        {4.0, 3.0, 0.0},
        {3.0, 4.0, -1.0},
        {0.0, -1.0, 4.0}
    };
    
    vector<double> b = {24.0, 30.0, -24.0};
    vector<double> x0 = {1.0, 1.0, 1.0};
    double omega = 1.25;
    
    auto [solution, iterations] = sorMethod(A, b, omega, x0, 1e-6);
    
    wcout << L"\n结果：" << endl;
    wcout << fixed << setprecision(FIXED_PREC);
    wcout << L"   x1 = " << solution[0] << endl;
    wcout << L"   x2 = " << solution[1] << endl;
    wcout << L"   x3 = " << solution[2] << endl;
    wcout << L"   迭代次数 = " << iterations << endl;

    wcout << L"\n代入检验：" << fixed << setprecision(FIXED_PREC) << endl;
    double eq1 = 4*solution[0] + 3*solution[1];
    double eq2 = 3*solution[0] + 4*solution[1] - solution[2];
    double eq3 = -solution[1] + 4*solution[2];
    wcout << L"   4*x1 + 3*x2       = " << eq1 << endl;
    wcout << L"   3*x1 + 4*x2 - x3  = " << eq2 << endl;
    wcout << L"        - x2 + 4*x3  = " << eq3 << endl;
    
    return {solution, iterations};
}

// ======================== Main Program ========================

int main() {
    SetConsoleOutputCP(65001); // 防止中文乱码
    SetConsoleCP(65001);
    _setmode(_fileno(stdout), _O_U16TEXT);
    _setmode(_fileno(stderr), _O_U16TEXT);

    wcout << wstring(70, L'=') << endl;
    wcout << wstring(70, L'=') << endl;
    
    // 读数据
    string filename = "data.csv";
    vector<DataPoint> data = readCSV(filename);
    
    if (data.empty()) {
        cerr << "Data loading failed!" << endl;
        return 1;
    }
    
    wcout << L"\n数据点数量：" << data.size() << endl;
    wcout << L"缺失数据：t = 6, 7, 8" << endl;
    
    // Part 1
    recoverMissingData(data);
    
    // Part 2
    vector<double> quadratic_coeffs = modelFitting(data);
    
    // Part 3
    double landing_time = predictLandingTime(quadratic_coeffs);
    
    // Part 4
    auto [thrust_solution, sor_iterations] = solveThrustEquations();
    
    // Summary
    printSeparator(L"结果汇总");
    
    wcout << L"\n插值结果：" << endl;
    wcout << fixed << setprecision(FIXED_PREC);
    wcout << L"  t=6: h=" << data[6].height << L" m" << endl;
    wcout << L"  t=7: h=" << data[7].height << L" m" << endl;
    wcout << L"  t=8: h=" << data[8].height << L" m" << endl;
    
    wcout << L"\n拟合函数（二次）：" << fixed << setprecision(SCI_PREC) << endl;
    wcout << L"  h(t) = " << quadratic_coeffs[2] << L" * t^2 + "
          << quadratic_coeffs[1] << L" * t + " << quadratic_coeffs[0] << endl;
    
    wcout << L"\n落地时间：" << endl;
    wcout << L"  t = " << fixed << setprecision(FIXED_PREC) << landing_time << endl;
    
    wcout << L"\nSOR 解：" << endl;
    wcout << L"  x1 = " << thrust_solution[0] << endl;
    wcout << L"  x2 = " << thrust_solution[1] << endl;
    wcout << L"  x3 = " << thrust_solution[2] << endl;
    wcout << L"  迭代次数 = " << sor_iterations << endl;

    wcout << L"\n" << wstring(70, L'=') << endl;
    
    return 0;
}

import joblib

def transpile_logistic_regression(model_path: str):
    model = joblib.load(model_path)
    coefs = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
    intercept = model.intercept_

    n_params = len(coefs) + 1

    c_code = '#include <stdio.h>\n#include <stdlib.h>\n\n'

    c_code += (
        'float power(float x, int p) {\n'
        '    if (p < 0) {\n'
        '        return 1.0 / power(x, -p);\n'
        '    }\n'
        '    float res = 1.0;\n'
        '    for (int i = 0; i < p; i++) {\n'
        '        res *= x;\n'
        '    }\n'
        '    return res;\n'
        '}\n\n'
    )

    c_code += (
        'int factorial(int n) {\n'
        '    if (n < 0) return 0;\n'
        '    if (n == 0 || n == 1) return 1;\n'
        '    int res = 1;\n'
        '    for (int i = 2; i <= n; i++) {\n'
        '        res *= i;\n'
        '    }\n'
        '    return res;\n'
        '}\n\n'
        )

    c_code += (
        'float exp_approx(float x, int n_terms) {\n'
        '    float res = 0.0;\n'
        '    for (int i = 0; i < n_terms; i++) {\n'
        '        res += power(x, i) / factorial(i);\n'
        '    }\n'
        '    return res;\n'
        '}\n\n'
    )

    c_code += (
        'float sigmoid(float x) {\n'
        '    return 1 / (1 + exp_approx(-x, 10));\n'
        '}\n'
    )

    c_code += (
        'float logistic_regression(float* features, float* thetas, int n_parameter) {\n'
        '    float pred = thetas[0];\n'
        '    for (size_t i = 0; i < n_parameter - 1; i++) {\n'
        '        pred += features[i] * thetas[i + 1];\n'
        '    }\n'
        '    return sigmoid(pred);\n'
        '}\n\n'
    )

    c_code += (
        'int main(int argc, char const *argv[]) {\n'
        f'    if (argc != {len(coefs) + 1}) {{\n'
        f'        printf("Usage: %s <f1> ... <f{len(coefs)}>\\n", argv[0]);\n'
        '        return 1;\n'
        '    }\n'
        f'    float thetas[] = {{{intercept[0]}, ' + ', '.join(map(str, coefs)) + '};\n'
        f'    float features[{len(coefs)}];\n'
        f'    for (int i = 0; i < {len(coefs)}; i++) {{\n'
        '        features[i] = atof(argv[i + 1]);\n'
        '    }\n'
        f'    float pred = logistic_regression(features, thetas, {n_params});\n'
        '    printf("%f", pred);\n'
        '    return 0;\n'
        '}\n'
    )

    with open("logistic_model.c", "w") as f:
        f.write(c_code)

    print('To compile the generated code, use :')
    print('gcc -o logistic_model logistic_model.c')

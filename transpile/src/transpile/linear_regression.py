import joblib

def transpile_linear_regression(model_path: str):
    model = joblib.load(model_path)
    coefs = model.coef_
    intercept = model.intercept_

    n_params = len(coefs) + 1

    c_code = '#include <stdio.h>\n#include <stdlib.h>\n\n'
    c_code += (
        'float linear_regression_prediction(float* features, float* thetas, int n_parameters) {\n'
        '    float pred = thetas[0];\n'
        '    for (size_t i = 0; i < n_parameters - 1; i++) {\n'
        '        pred += features[i] * thetas[i + 1];\n'
        '    }\n'
        '    return pred;\n'
        '}\n\n'
    )

    c_code += (
        'int main(int argc, char const *argv[]) {\n'
        f'    if (argc != {len(coefs) + 1}) {{\n'
        f'        printf("Usage: %s <f1> ... <f{len(coefs)}>\\n", argv[0]);\n'
        '        return 1;\n'
        '    }\n'
        f'    float thetas[] = {{{intercept}, ' + ', '.join(map(str, coefs)) + '};\n'
        f'    float features[{len(coefs)}];\n'
        f'    for (int i = 0; i < {len(coefs)}; i++) {{\n'
        '        features[i] = atof(argv[i + 1]);\n'
        '    }\n'
        f'    float pred = linear_regression_prediction(features, thetas, {n_params});\n'
        '    printf("%f", pred);\n'
        '    return 0;\n'
        '}\n'
    )

    with open("linear_model.c", "w") as f:
        f.write(c_code)

    print('To compile the generated code, use :')
    print('gcc -o linear_model linear_model.c')

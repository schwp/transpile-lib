import joblib
import numpy as np

model = joblib.load("model/linear_regression.joblib")
coefs = model.coef_
intercept = model.intercept_

c_code = '#include <stdio.h>\n\n'
c_code += f'float prediction(float *features, int n_feature) {{\n'
c_code += f'    float result = {intercept};\n'
for i, coef in enumerate(coefs):
    c_code += f'    result += {coef} * features[{i}];\n'
c_code += f'    return result;\n'
c_code += '}\n\n'

features = ', '.join([str(float(np.random.rand())) for _ in range(len(coefs))])
c_code += f'int main() {{\n'
c_code += f'    float features[{len(coefs)}] = {{{features}}};\n'
c_code += f'    float pred = prediction(features, {len(coefs)});\n'
c_code += f'    printf("Prediction: %f\\n", pred);\n'
c_code += f'    return 0;\n'
c_code += '}\n'

with open("generated_model.c", "w") as f:
    f.write(c_code)

print('To compile the generated C code, use :')
print('gcc -o generated_model generated_model.c')

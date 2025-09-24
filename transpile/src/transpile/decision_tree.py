def transpile_decision_tree():
    c_code = '#include <stdio.h>\n#include <stdlib.h>\n\n'
    c_code += (
        'int simple_tree(float* features, int n_features) {\n'
        '    return (features[0] <= 0.0) & (features[1] <= 0.0);\n'
        '}\n\n'
    )

    c_code += (
        'int main(int argc, char const *argv[]) {\n'
        f'    if (argc < 3) {{\n'
        f'        printf("Usage: %s <f1> ... <fn>\\n", argv[0]);\n'
        '        return 1;\n'
        '    }\n'
        f'    float features[argc - 1];\n'
        f'    for (int i = 0; i < argc - 1; i++) {{\n'
        '        features[i] = atof(argv[i + 1]);\n'
        '    }\n'
        f'    int pred = simple_tree(features, argc - 1);\n'
        '    printf("%d", pred);\n'
        '    return 0;\n'
        '}\n'
    )

    with open("decision_tree.c", "w") as f:
        f.write(c_code)

    print('To compile the generated code, use :')
    print('gcc -o decision_tree decision_tree.c')

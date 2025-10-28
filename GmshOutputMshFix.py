import re

def parse_physical_names(msh_lines):
    """
    Возвращает словарь: геометрический тег (entity_tag) → physical tag (physical_tag)
    """
    phys_map = {}
    start = msh_lines.index('$PhysicalNames') + 2
    n_phys = int(msh_lines[start - 1])
    for i in range(start, start + n_phys):
        parts = msh_lines[i].split()
        dim = int(parts[0])
        physical_tag = int(parts[1])
        name = parts[2].strip('"')
        # В .geo файле обычно видно: Physical Curve("name", physical_tag) = {entity_tag};
        # entity_tag не содержится явно, поэтому для сопоставления нужен .geo файл.
        # Но в .msh физгруппа с тегом physical_tag соответствует entity_tag, который будет в 5 столбце Elements.
        phys_map[physical_tag] = name
    return phys_map

def parse_geo_physical_entities(geo_lines):
    """
    Возвращает словарь: геометрический тег (entity_tag) → physical tag (physical_tag)
    """
    entity_to_phys = {}
    pattern = re.compile(r'Physical (?:Line|Curve|Surface|Point)\s*\(\s*"([^"]+)"\s*,\s*(\d+)\s*\)\s*=\s*\{([^\}]+)\};')
    for line in geo_lines:
        m = pattern.search(line)
        if m:
            name = m.group(1)
            physical_tag = int(m.group(2))
            entities = [int(e.strip()) for e in m.group(3).split(',')]
            for entity in entities:
                entity_to_phys[entity] = physical_tag
    return entity_to_phys

def fix_elements(msh_lines, entity_to_phys):
    in_elements = False
    n_elem = 0
    out_lines = []
    for line in msh_lines:
        if line.strip() == '$Elements':
            in_elements = True
            out_lines.append(line if line.endswith('\n') else line + '\n')
            continue
        if line.strip() == '$EndElements':
            in_elements = False
            out_lines.append(line if line.endswith('\n') else line + '\n')
            continue
        if in_elements:
            if n_elem == 0:
                n_elem = int(line.strip())
                out_lines.append(line if line.endswith('\n') else line + '\n')
                continue
            parts = line.strip().split()
            if len(parts) < 6:
                out_lines.append(line if line.endswith('\n') else line + '\n')
                continue
            elem_type = int(parts[1])
            num_tags = int(parts[2])
            phys_tag = int(parts[3])
            geo_tag = int(parts[4])
            if phys_tag == 0 and geo_tag in entity_to_phys:
                parts[3] = str(entity_to_phys[geo_tag])
                out_lines.append(' '.join(parts) + '\n')
            else:
                out_lines.append(line if line.endswith('\n') else line + '\n')
        else:
            out_lines.append(line if line.endswith('\n') else line + '\n')
    return out_lines


def main(geo_path, msh_path, output_path):
    with open(geo_path, 'r', encoding='utf-8') as f:
        geo_lines = f.readlines()
    with open(msh_path, 'r', encoding='utf-8') as f:
        msh_lines = f.readlines()

    # Сопоставляем геометрический тег → physical tag по .geo
    entity_to_phys = parse_geo_physical_entities(geo_lines)
    # Исправляем раздел $Elements
    fixed_msh_lines = fix_elements(msh_lines, entity_to_phys)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(fixed_msh_lines)

# if __name__ == '__main__':
#     import sys
#     if len(sys.argv) != 4:
#         print('Использование: python fix_gmsh_elements.py input.geo input.msh output.msh')
#     else:
#         main(sys.argv[1], sys.argv[2], sys.argv[3])
main(r"D:\gmsh-4.13.1-Windows64\testModels\\tReverse.geo", r"D:\\gmsh-4.13.1-Windows64\\testModels\\tReverse-testmsh", r"D:\\gmsh-4.13.1-Windows64\\testModels\\tReverse-5k.msh")
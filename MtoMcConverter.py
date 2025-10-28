import re

def convert_points_to_meters(geo_str):
    def repl(match):
        point_num = match.group(1)
        x = float(match.group(2)) * 1e-6
        y = float(match.group(3)) * 1e-6
        z = float(match.group(4)) * 1e-6
        return f"Point({point_num}) = {{{x:.9f}, {y:.9f}, {z:.9f}, lc}};"
    
    pattern = re.compile(r'Point\((\d+)\) = \{([\d.]+), ([\d.]+), ([\d.]+), lc\};')
    return pattern.sub(repl, geo_str)

# Пример использования: читаем оригинал и пишем преобразованный файл
with open('tlong.geo', 'r') as f:
    geo_text = f.read()

converted_geo_text = convert_points_to_meters(geo_text)

with open('tlong_converted.geo', 'w') as f:
    f.write(converted_geo_text)

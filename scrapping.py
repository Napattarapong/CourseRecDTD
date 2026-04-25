import re

courses = []
current_block = []

def is_course_start(line):
    return re.match(r"^\s*\d+\s+23\d{5}", line)

def is_noise(line):
    return (
        "สำนักงานการทะเบียน" in line
        or "ทะเบียนรายวิชา" in line
        or "หน้า" in line
        or "คณะ" in line
        or "ลำดับที่" in line
        or "รหัส" in line
        or "----" in line
        or line.strip() == ""
        or "\x0c" in line
    )

with open("23miscu-0109-ORpt.txt", "r", encoding="tis-620", errors="ignore") as f:
    for line in f:

        if is_noise(line):
            continue

        if is_course_start(line):
            if current_block:
                courses.append(current_block)
            current_block = [line]
        else:
            if current_block:
                current_block.append(line)

    if current_block:
        courses.append(current_block)


filtered = []

for block in courses:
    first_line = block[0]

    if re.search(r"\b2301\d{3}\b", first_line):
        filtered.append(block)


for block in filtered:
    print("".join(block))
    print("-" * 80)

with open("2301_courses.txt", "w", encoding="utf-8") as out:
    for block in filtered:
        out.write("".join(block))
        out.write("\n" + "-"*80 + "\n")
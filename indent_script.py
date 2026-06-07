with open('interactive_interview_coach.py', 'r') as f:
    lines = f.readlines()

# Find the else: line
else_line = None
for i, line in enumerate(lines):
    if line.strip() == 'else:':
        else_line = i
        break

if else_line is not None:
    # Indent all lines after else: with 4 spaces
    for i in range(else_line + 1, len(lines)):
        if not lines[i].startswith('    '):  # If not already indented
            lines[i] = '    ' + lines[i]

    # Write back
    with open('interactive_interview_coach.py', 'w') as f:
        f.writelines(lines)

    print("Indented all lines after else:")
else:
    print("Could not find else: line")
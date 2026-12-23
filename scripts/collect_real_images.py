import os
import shutil

sources = [
    r"Dataset1\normal\Normal",
    r"Dataset1\Pneumonia\PNEUMONIA"
]

destination = r"dataset\Real"

os.makedirs(destination, exist_ok=True)

count = 0

for source in sources:

    for file in os.listdir(source):

        src_file = os.path.join(source, file)

        if os.path.isfile(src_file):

            new_name = f"{count}_{file}"

            dst_file = os.path.join(
                destination,
                new_name
            )

            shutil.copy2(
                src_file,
                dst_file
            )

            count += 1

print(f"Copied {count} images")
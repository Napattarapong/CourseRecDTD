import os

# เพิ่มโค้ดนี้ไว้บรรทัดแรกๆ ของฟังก์ชัน main()
print(f"Current Working Directory: {os.getcwd()}")
print(f"Files in directory: {os.listdir('.')}")
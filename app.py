from product import singleton1  
import threading,time
def task1():
    print(singleton1)


for i in range(10):
    t = threading.Thread(target=task1)
    t.start()
"""
__new__():
静态方法，创建类的实例
实例化对象时优先于 __init__ 执行
控制实例的创建过程，并决定是否调用 __init__ 方法

__init__():
第一个参数是 self,表示当前实例。
不返回任何值(必须返回 None)。
在 __new__ 方法之后调用。

"""
import threading,time

#模块
class Singleton1(object):
    def foo(self):
        print("Singleton1")
    def __init__(self):
        time.sleep(1)
    
singleton1 = Singleton1()




#装饰器
def Singleton2(cls):
    _instance = {}

    def _singleton(*args, **kargs):
        if cls not in _instance:
            _instance[cls] = cls(*args, **kargs)
        return _instance[cls]

    return _singleton

#类,无法支持多线程
class Singleton3(object):
    _instance_lock = threading.Lock()
    def __init__(self):
        time.sleep(1)

    @classmethod
    def instance(cls, *args, **kwargs):
        if not hasattr(Singleton3, "_instance"):
            with Singleton3._instance_lock:
                if not hasattr(Singleton3, "_instance"):
                    Singleton3._instance = Singleton3(*args, **kwargs)
        return Singleton3._instance

@Singleton2
class A(object):
    a = 1
    def __init__(self, x=0):
        time.sleep(1)
        self.x = x



"""
生产常用
"""
class Singleton:
    _instance: typing.Optional["Singleton"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        # 双重检查锁：第一层避免每次加锁，第二层保证唯一创建
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    # 可选：初始化参数（如果需要）
                    cls._instance._init(*args, **kwargs)
        return cls._instance

    def _init(self, name: str = "default"):
        """替代__init__，避免每次调用__new__都执行初始化"""
        self.name = name


def task1(arg):
    obj = Singleton3.instance()
    print(obj)

def task2(arg):
    obj = A(2)
    print(obj)

if __name__ == '__main__':
    a1 = A(2)
    print(a1)
    a2 = A(3)
    print(a2)

    for i in range(10):
        t = threading.Thread(target=task1,args=[i,])
        t.start()

    time.sleep(5)
    obj = Singleton3.instance()
    print(obj)
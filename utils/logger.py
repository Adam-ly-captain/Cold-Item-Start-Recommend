from datetime import datetime
import threading
import os

class Logger:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, filepath=None):
        with cls._lock:
            if cls._instance is None:
                if filepath is None:
                    raise ValueError("Logger must be initialized with a filepath the first time.")
                cls._instance = super().__new__(cls)
                cls._instance.filepath = filepath
            return cls._instance

    def save(self, message, log_file_name=None, sub_dic_path=None, date_to_filename=True):
        if log_file_name:
            dic_path = f"{self.filepath}/{sub_dic_path}"
        else:
            dic_path = self.filepath

        if date_to_filename:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            # get current date for log file naming
            year, month, day = now.split(" ")[0].split("-")
            if log_file_name:
                completed_file_name = f"{dic_path}/{log_file_name}_{year}-{month}-{day}.log"
            else:
                completed_file_name = f"{dic_path}/{year}-{month}-{day}.log"
        else:
            if log_file_name:
                completed_file_name = f"{dic_path}/{log_file_name}.log"
            else:
                raise ValueError("The name of log files can not be null")
            
        os.makedirs(os.path.dirname(completed_file_name), exist_ok=True)
        with open(completed_file_name, 'a', encoding='utf-8') as f:
            f.write(f"{now} - {message}\n")

    def log(self, message):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"{now} - {message}")

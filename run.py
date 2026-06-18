import subprocess
import sys
import os
import time

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to virtualenv python interpreter
    if os.name == 'nt':
        python_exe = os.path.join(root_dir, 'venv', 'Scripts', 'python.exe')
    else:
        python_exe = os.path.join(root_dir, 'venv', 'bin', 'python')
        
    if not os.path.exists(python_exe):
        print(f"Error: Virtual environment python not found at '{python_exe}'.")
        print("Please set up the virtual environment first using: py -3.12 -m venv venv")
        sys.exit(1)
        
    print("Starting Backend (FastAPI) on port 8000...")
    backend_dir = os.path.join(root_dir, 'Backend')
    # Run uvicorn using the virtualenv python
    backend_proc = subprocess.Popen(
        [python_exe, '-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', '8000', '--reload'],
        cwd=backend_dir
    )
    
    # Give the backend a couple of seconds to start up
    time.sleep(2)
    
    print("Starting Frontend (Streamlit)...")
    frontend_dir = os.path.join(root_dir, 'Frontend')
    # Run streamlit using the virtualenv python
    frontend_proc = subprocess.Popen(
        [python_exe, '-m', 'streamlit', 'run', 'app.py', '--server.port', '8501'],
        cwd=frontend_dir
    )
    
    print("\nBoth services are starting up!")
    print("- Backend:  http://127.0.0.1:8000")
    print("- Frontend: http://127.0.0.1:8501")
    print("\nPress Ctrl+C to terminate both processes.")
    
    try:
        # Keep the main script alive and wait for processes
        while True:
            backend_rc = backend_proc.poll()
            frontend_rc = frontend_proc.poll()
            if backend_rc is not None:
                print(f"Backend exited with return code {backend_rc}")
                break
            if frontend_rc is not None:
                print(f"Frontend exited with return code {frontend_rc}")
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping Backend and Frontend...")
    finally:
        # Terminate processes
        try:
            backend_proc.terminate()
        except Exception:
            pass
        try:
            frontend_proc.terminate()
        except Exception:
            pass
        print("Done!")

if __name__ == '__main__':
    main()

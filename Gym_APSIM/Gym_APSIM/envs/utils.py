import zmq
import msgpack
import subprocess

# Set up a listening server on a random port
def start_apsim(apsim_dir):
    apsim = {}
    
    # The simulation will connect back to this port:
    context = zmq.Context()
    apsim['apsim_socket'] = context.socket(zmq.REP)
    apsim['apsim_socket'].bind("tcp://0.0.0.0:0")
    apsim['random_port'] = apsim['apsim_socket'].getsockopt(zmq.LAST_ENDPOINT).decode().split(":")[-1]
	
    # print(apsim["random_port"])

    apsim['process'] = subprocess.Popen([
        "/usr/bin/dotnet",
        f"{apsim_dir}/bin/Debug/net8.0/ApsimZMQServer.dll",
        "-p", apsim['random_port'],
        "-P", "interactive",
        "-f", f"{apsim_dir}/Tests/Simulation/ZMQ-Sync/ZMQ-sync.apsimx"
    ])

    return apsim

# Send a command, eg resume/set/get
def send_command(socket, command, args=None):
    socket.send_string(command, zmq.SNDMORE if args else 0)
    if args:
        for i, arg in enumerate(args):
            socket.send(msgpack.packb(arg), zmq.SNDMORE if i < len(args) - 1 else 0)

def terminate_apsim(apsim):
    apsim['apsim_socket'].close()
    apsim['process'].terminate()

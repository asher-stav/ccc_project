First, you need pybind11 and CMake. For that, we use conda and create a virtual environment

`conda create -n he_env python=3.13 pybind11 cmake -c conda-forge -y`

`conda activate he_env`.

Now, we need to install GMP. For that, we use the commands

`sudo apt update`

`sudo apt install build-essential libgmp-dev libntl-dev git -y`

Next, we build Microsoft SEAL:

`cd ~`

`git clone https://github.com/microsoft/SEAL.git`

`cd SEAL`

`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`

`cmake --build build -j4`

`sudo cmake --install build`

After that, we build HElib:

`cd ~`

`git clone https://github.com/homenc/HElib.git`

`cd HElib`

`mkdir build & cd build`

`cmake -DCMAKE_BUILD_TYPE=Release ..`

`make -j4`

`sudo make install`

Ok, after we did that we connect everything to the ccc_project:

`cd ccc_project`

`mkdir build`

`cd build`

`rm -rf *`

`cmake ..`

`make -j4`

Then you should set your Python Path:

`export PYTHONPATH="/path/to/ccc_project/build/python"`

With that, you can run your tests!!!

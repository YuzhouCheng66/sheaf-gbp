# Compute commands by stage

Extracted from PBS jobs. The snippets give compiler flags, arguments and shard counts. Use a separate scratch tree with the corresponding sources, prerequisites, logs, runtime and input files. The order here is alphabetical. Superseded attempts may appear alongside their replacements. Scheduler setup and output hashes are omitted. Set PBS_JOBID to a unique local run identifier outside PBS.

## irisadded

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisdata.py "$i" 10 added ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisblend

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisblend.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irischeck

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristree.cpp -o "$exe"
python3 -Bu shift/src/irischeck.py "$exe"
~~~

## irisdetail

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisdetail.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisextend

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/irisstream.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisextend.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisgate

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisgate.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irishistory

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristiming.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irishistory.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisledger

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristiming.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisledger.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irislevels

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristiming.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irislevels.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irislink

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irislink.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisliveadded

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristree.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irislive.py "$i" 10 "$exe" added ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisliveroad

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristree.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irislive.py "$i" 10 "$exe" road ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisonline

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristree.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisonline.py "$i" 10 "$exe" both ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irispower

~~~bash

pids=()
for ((i=0;i<2;i++));do ( python3 -Bu shift/src/irispower.py "$i" 2 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irispowerget

~~~bash
python3 -Bu shift/src/irispowerfetch.py
~~~

## irisreplicate

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristree.cpp -o "$exe"
python3 -Bu shift/src/irisreplicate.py "$exe"
~~~

## irisroad

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisdata.py "$i" 10 road ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisroute

~~~bash

pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisroute.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irissteps

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristiming.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irissteps.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## irisstream

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/irisstream.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/irisstream.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## iristiming

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristiming.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/iristiming.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## iristransfer

~~~bash
exe="${TMPDIR:-/tmp}/iris-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/iristiming.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/iristransfer.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

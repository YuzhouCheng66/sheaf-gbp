# Compute commands by stage

Extracted from PBS jobs. The snippets give compiler flags, arguments and shard counts. Use a separate scratch tree with the corresponding sources, prerequisites, logs, runtime and input files. The order here is alphabetical. Superseded attempts may appear alongside their replacements. Scheduler setup and output hashes are omitted. Set PBS_JOBID to a unique local run identifier outside PBS.

## jadebp

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp shift/src/jadebp.cpp -o "$exe"
pids=()
for ((i=0;i<4;i++));do ( python3 -Bu shift/src/jadebp.py "$i" 4 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadecalendar

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<4;i++));do ( python3 -Bu shift/src/jadecalendar.py "$i" 4 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadedual

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadedual.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadedual.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadefetch

~~~bash
python3 -Bu shift/src/jadefetch.py
~~~

## jadegram

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadegram.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jademask

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jademask.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadenative

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadenative.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadenatural

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadenatural.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadeorder

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadeorder.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadeorder.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadepath

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadepath.cpp -o "$exe"
python3 -Bu shift/src/jadepath.py "$exe"
~~~

## jadeprior

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadeprior.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jaderecheck

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadedual.cpp -o "$exe"
pids=()
for ((i=0;i<4;i++));do ( python3 -Bu shift/src/jaderecheck.py "$i" 4 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadescore

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadescore.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadestress

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<4;i++));do ( python3 -Bu shift/src/jadestress.py "$i" 4 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadeteacher

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadeteacher.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/jadeteacher.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## jadetrial

~~~bash
exe="${TMPDIR:-/tmp}/jade-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp shift/src/jadecore.cpp -o "$exe"
pids=()
for ((i=0;i<2;i++));do ( python3 -Bu shift/src/jadetrial.py "$i" 2 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

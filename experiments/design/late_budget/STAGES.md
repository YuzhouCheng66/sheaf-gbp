# Compute commands by stage

Extracted from PBS jobs. The snippets give compiler flags, arguments and shard counts. Use a separate scratch tree with the corresponding sources, prerequisites, logs, runtime and input files. The order here is alphabetical. Superseded attempts may appear alongside their replacements. Scheduler setup and output hashes are omitted. Set PBS_JOBID to a unique local run identifier outside PBS.

## atriumad

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumad.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumah

~~~bash

pids=()
for ((i=0;i<4;i++));do python3 -Bu shift/src/atriumah.py "$i" 4 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumaj

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumaj.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumbox

~~~bash

exe="${TMPDIR:-/tmp}/atrium-$PBS_JOBID"
g++ -O3 -std=c++17 -fno-strict-overflow -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumbox.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do (python3 -B shift/src/atriumprice.py "$i" 8 | "$exe" > "results/shift/atrium-box$i.csv") & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumceil

~~~bash

exe="${TMPDIR:-/tmp}/atrium-$PBS_JOBID"
g++ -O3 -std=c++17 -fno-strict-overflow -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumceiling.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do (python3 -B shift/src/atriumprice.py "$i" 8 | "$exe" > "results/shift/atrium-discrete$i.csv"; python3 -B shift/src/atriumspan.py "$i" 8 verify | "$exe" > "results/shift/atrium-continuous$i.csv") & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumcert

~~~bash

pids=()
for ((i=0;i<8;i++));do python3 -Bu shift/src/atriumcert.py "$i" 8 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumcheck

~~~bash

exe="${TMPDIR:-/tmp}/atrium-$PBS_JOBID"
g++ -O3 -std=c++17 -fno-strict-overflow -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumverify.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do (python3 -B shift/src/atriumrecheck.py "$i" 8 | "$exe" 5620 > "results/shift/atrium-check$i.csv") & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumcommon

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumcommon.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumdays

~~~bash
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumdays.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumdigits

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumdigits.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumfeat

~~~bash

pids=()
for ((i=0;i<8;i++));do python3 -Bu shift/src/atriumfeatures.py "$i" 8 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumflow

~~~bash
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumflow.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumhar

~~~bash

pids=()
for ((i=0;i<4;i++));do python3 -Bu shift/src/atriumhar.py "$i" 4 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumharfix

~~~bash

pids=()
for ((i=0;i<4;i++));do python3 -Bu shift/src/atriumhar.py "$i" 4 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumhc

~~~bash

pids=()
for ((i=0;i<4;i++));do python3 -Bu shift/src/atriumhc.py "$i" 4 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumhl

~~~bash

pids=()
for ((i=0;i<4;i++));do python3 -Bu shift/src/atriumhl.py "$i" 4 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumjudge

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumjudge.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumjudgefix

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumjudge.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumlift

~~~bash

pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumlift.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumlot

~~~bash
lib="${TMPDIR:-/tmp}/lot-$PBS_JOBID.so"
g++ -O3 -std=c++17 -shared -fPIC shift/src/atriumlot.cpp -o "$lib"
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumlot.py "$i" 10 "$lib" & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriummatch

~~~bash
lib="${TMPDIR:-/tmp}/match-$PBS_JOBID.so"
g++ -O3 -std=c++17 -shared -fPIC shift/src/atriummatch.cpp -o "$lib"
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumlot.py "$i" 10 "$lib" & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumopen

~~~bash
lib="${TMPDIR:-/tmp}/open-$PBS_JOBID.so"
g++ -O3 -std=c++17 -shared -fPIC shift/src/atriumopen.cpp -o "$lib"
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumopen.py "$i" 10 "$lib" & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumoracle

~~~bash
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumoracle.py "$i" & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumreplay

~~~bash
for n in cert tight check; do sha256sum --quiet -c "results/shift/atrium-${n}out.sha256"; done
python3 -B shift/src/atriumreplay.py 8 >results/shift/atrium-replay0.csv
~~~

## atriumroad

~~~bash
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumroad.py "$i" 10 & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumsix

~~~bash
pids=()
for ((i=0;i<10;i++));do python3 -Bu shift/src/atriumsix.py "$i" & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumspan

~~~bash

exe="${TMPDIR:-/tmp}/atrium-$PBS_JOBID"
g++ -O3 -std=c++17 -fno-strict-overflow -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumbox.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do (python3 -B shift/src/atriumspan.py "$i" 8 | "$exe" > "results/shift/atrium-cover$i.csv") & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## atriumtight

~~~bash

exe="${TMPDIR:-/tmp}/atrium-$PBS_JOBID"
g++ -O3 -std=c++17 -fno-strict-overflow -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumtight.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do (python3 -B shift/src/atriumrank.py "$i" 8 | "$exe" > "results/shift/atrium-tight$i.csv") & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

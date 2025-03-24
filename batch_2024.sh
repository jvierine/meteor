cfgs="cfg/maarsy_2024_01.ini cfg/maarsy_2024_02.ini cfg/maarsy_2024_03.ini cfg/maarsy_2024_04.ini cfg/maarsy_2024_05.ini cfg/maarsy_2024_06.ini cfg/maarsy_2024_07.ini cfg/maarsy_2024_08.ini cfg/maarsy_2024_09.ini cfg/maarsy_2024_10.ini cfg/maarsy_2024_11.ini cfg/maarsy_2024_12.ini"

for d in $cfgs
do
    echo $d
    mpirun -np 48 python3 simple_stupid.py -c $d 
    mpirun -np 48 python3 simple_image.py -c $d
    mpirun -np 48 python3 msis_trajectory.py -r -c $d
    python3 gather_results.py -c $d
    python3 filter_insteresting.py -c $d
    mpirun -np 48 python3 orbit_det.py -c $d
    python3 collect_keps.py -c $d
done

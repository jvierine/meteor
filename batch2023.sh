
#cfgs="cfg/geminids_300_2023_01.ini cfg/geminids_300_2023_02.ini cfg/geminids_300_2023_03.ini cfg/geminids_300_2023_04.ini cfg/geminids_300_2023_05.ini cfg/geminids_300_2023_06.ini cfg/geminids_300_2023_07.ini cfg/geminids_300_2023_08.ini cfg/geminids_300_2023_09.ini cfg/geminids_300_2023_10.ini"
#cfgs="cfg/geminids_300_2023_01.ini cfg/geminids_300_2023_02.ini cfg/geminids_300_2023_03.ini cfg/geminids_300_2023_04.ini cfg/geminids_300_2023_05.ini cfg/geminids_300_2023_06.ini 
cfgs="cfg/geminids_300_2023_11.ini cfg/geminids_150_2023_12.ini cfg/geminids_300_2023_12.ini"
for d in $cfgs
do
    echo $d
    mpirun -np 48 python3 simple_stupid.py -c $d 
    mpirun -np 48 python3 simple_image.py -c $d
    mpirun -np 48 python3 msis_trajectory.py -c $d
    python3 gather_results.py -c $d
    python3 filter_insteresting.py -c $d
    mpirun -np 48 python3 orbit_det.py -c $d
    python3 collect_keps.py -c $d
done
	     

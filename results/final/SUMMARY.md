# Final-report experiments (overnight run)

## Run log / failures

- 12-02 01:27 night1 start
- 12-02 01:27 2b demo SFT NOT RUN: none of the 6 changed Goal tasks has a LIBERO-Goal demo with the same goal (cream cheese->stove front, wine bottle->plate, plate->stove, plate->cabinet top, wine bottle->bowl, cream cheese->rack)
- 12-02 01:32 restarted night1: the first start used the BDDL sentence instead of the training instruction for the forgetting check; its few episodes are in 3_forgetting/base and 3_forgetting/rwr_r1 (ignore, not used)
- 12-02 01:32 night1 start
- 12-02 01:32 2b demo SFT NOT RUN: none of the 6 changed Goal tasks has a LIBERO-Goal demo with the same goal (cream cheese->stove front, wine bottle->plate, plate->stove, plate->cabinet top, wine bottle->bowl, cream cheese->rack)
- 12-02 01:54 trained so far: ['seed1_all6', 'seed1_splitA']
- 12-02 02:17 trained so far: ['seed1_all6', 'seed1_splitA', 'seed1_splitB', 'seed2_all6']
- 12-02 02:20 done forget/base: 200 episode files in results/final/3_forgetting/eval_base
- 12-02 02:20 done forget/rwr_r1: 200 episode files in results/final/3_forgetting/eval_rwr_r1
- 12-02 02:34 trained so far: ['seed1_all6', 'seed1_splitA', 'seed1_splitB', 'seed2_all6', 'seed2_splitA', 'seed2_splitB']
- 12-02 02:50 trained so far: ['seed1_all6', 'seed1_splitA', 'seed1_splitB', 'seed2_all6', 'seed2_splitA', 'seed2_splitB', 'nofilter_all6', 'nofilter_splitA']
- 12-02 03:03 trained so far: ['seed1_all6', 'seed1_splitA', 'seed1_splitB', 'seed2_all6', 'seed2_splitA', 'seed2_splitB', 'nofilter_all6', 'nofilter_splitA', 'nofilter_splitB']
- 12-02 04:14 done eval12/seed1_all6: 120 episode files in results/final/1_eval_seed/seed1/all6_eval
- 12-02 04:14 done eval12/seed1_splitA: 40 episode files in results/final/1_eval_seed/seed1/splitA_eval
- 12-02 04:14 done eval12/seed1_splitB: 40 episode files in results/final/1_eval_seed/seed1/splitB_eval
- 12-02 04:14 done eval12/seed2_all6: 120 episode files in results/final/1_eval_seed/seed2/all6_eval
- 12-02 05:27 done eval12/seed2_splitA: 40 episode files in results/final/1_eval_seed/seed2/splitA_eval
- 12-02 05:27 done eval12/seed2_splitB: 40 episode files in results/final/1_eval_seed/seed2/splitB_eval
- 12-02 05:27 done eval12/nofilter_all6: 120 episode files in results/final/2a_nofilter/all6_eval
- 12-02 05:27 done eval12/nofilter_splitA: 40 episode files in results/final/2a_nofilter/splitA_eval
- 12-02 05:53 done eval12/nofilter_splitB: 40 episode files in results/final/2a_nofilter/splitB_eval
- 12-02 05:54 night1 end
- 12-02 05:56 night2 start
- 12-02 07:30 done pos/pos_base: 240 episode files in results/final/4_position/base
- 12-02 07:30 done pos/pos_inject: 80 episode files in results/final/4_position/inject_near
- 12-02 07:35 done 5_grpo smoke test
- 12-02 07:35 night2 end
- 12-02 09:32 night3 (2c on-policy RWR) start
- 12-02 10:51 done c_collect/collect: 180 episode files in results/final/2c_onpolicy/collect
- 12-02 11:21 2c trained: ['onpolicy_all6', 'onpolicy_splitA', 'onpolicy_splitB']
- 12-02 12:49 night3 resume on the new host (1 GPU, EGL device 1): finishing the 2c evaluation; existing episodes are kept
- 12-02 13:50 done c_eval2/onpolicy_all6: 120 episode files in results/final/2c_onpolicy/all6_eval
- 12-02 13:50 done c_eval2/onpolicy_splitA: 40 episode files in results/final/2c_onpolicy/splitA_eval
- 12-02 13:50 done c_eval2/onpolicy_splitB: 40 episode files in results/final/2c_onpolicy/splitB_eval


## 1. RWR round 1 with different TRAINING seeds

Held-out initial states 30-49, changed instruction, no injection, sampling seed 42. `leave-out` = models trained on 4 conditions, evaluated on the 2 unseen ones (splits A + B, 80 episodes).

                                  n instructed_first original_task_done changed_goal_success leave_out_instructed_first
model                                                                                                                  
original model (no training)    120             40.0               49.2                  3.3                     8 / 80
RWR, training seed 0 (midterm)  120             94.2                0.0                  3.3                    49 / 80
RWR, training seed 1            120             95.0                0.8                  3.3                    42 / 80
RWR, training seed 2            120             91.7                2.5                  0.8                    37 / 80

Per condition, instructed object touched first (of 20), all-6 models:

                                          seed 0  seed 1  seed 2
task                                                            
push_the_plate_to_the_front_of_the_stove      17      18      18
put_the_bowl_on_the_plate                     20      20      20
put_the_bowl_on_the_stove                     17      17      13
put_the_bowl_on_top_of_the_cabinet            20      20      20
put_the_cream_cheese_in_the_bowl              20      20      20
put_the_wine_bottle_on_the_rack               19      19      19

Per unseen condition, instructed object touched first (of 20), leave-out models:

                                          seed 0  seed 1  seed 2
task                                                            
push_the_plate_to_the_front_of_the_stove      11       5       3
put_the_bowl_on_the_stove                      0       0       0
put_the_bowl_on_top_of_the_cabinet            19      19      15
put_the_wine_bottle_on_the_rack               19      18      19

## 2. Comparison arms

### 2a. Same 180 injection rollouts WITHOUT the reward filter

                                                n instructed_first original_task_done changed_goal_success leave_out_instructed_first
model                                                                                                                                
RWR (reward-weighted, midterm)                120             94.2                0.0                  3.3                    49 / 80
no reward filter (all 180 rollouts, uniform)  120             82.5                8.3                  0.0                    39 / 80

Per condition, instructed object touched first (of 20):

                                          RWR  no filter
task                                                    
push_the_plate_to_the_front_of_the_stove   17         17
put_the_bowl_on_the_plate                  20         20
put_the_bowl_on_the_stove                  17          4
put_the_bowl_on_top_of_the_cabinet         20         19
put_the_cream_cheese_in_the_bowl           20         20
put_the_wine_bottle_on_the_rack            19         19

Training data: 156 of 180 rollouts already have reward 1 (87 %), so the unfiltered set differs from the filtered one by 24 episodes.

### 2c. On-policy RWR WITHOUT injection (original model's own rollouts, reward-filtered)

Training data = 180 rollouts of the ORIGINAL model with the changed instruction and no injection (initial states 0-29). Reward-1 episodes per condition (of 30):

                                          on-policy (no injection)  injection rollouts (round 1 data)
task                                                                                                 
push_the_plate_to_the_front_of_the_stove                         5                                 22
put_the_bowl_on_the_plate                                       30                                 30
put_the_bowl_on_the_stove                                        0                                 15
put_the_bowl_on_top_of_the_cabinet                               0                                 29
put_the_cream_cheese_in_the_bowl                                30                                 30
put_the_wine_bottle_on_the_rack                                 13                                 30

Held-out comparison:

                                                     n instructed_first original_task_done changed_goal_success leave_out_instructed_first
model                                                                                                                                     
original model (no training)                       120             40.0               49.2                  3.3                     8 / 80
RWR round 1 (injection rollouts, reward-weighted)  120             94.2                0.0                  3.3                    49 / 80
no reward filter (injection rollouts, uniform)     120             82.5                8.3                  0.0                    39 / 80
on-policy RWR (no injection, reward-weighted)      120             58.3               40.8                  4.2                    24 / 80

Per condition, instructed object touched first (of 20), all-6 models:

                                          original  RWR round 1  no filter  on-policy RWR
task                                                                                     
push_the_plate_to_the_front_of_the_stove         4           17         17             11
put_the_bowl_on_the_plate                       20           20         20             20
put_the_bowl_on_the_stove                        0           17          4              0
put_the_bowl_on_top_of_the_cabinet               0           20         19              0
put_the_cream_cheese_in_the_bowl                20           20         20             20
put_the_wine_bottle_on_the_rack                  4           19         19             19

### 2b. Demo SFT

Not run. None of the 6 changed Goal tasks has a LIBERO-Goal demonstration with the same goal:
- push_the_plate_to_the_front_of_the_stove: changed goal `cream cheese -> stove front` - no demo
- put_the_bowl_on_the_plate: changed goal `wine bottle -> plate` - no demo
- put_the_bowl_on_the_stove: changed goal `plate -> stove` - no demo
- put_the_bowl_on_top_of_the_cabinet: changed goal `plate -> cabinet top` - no demo
- put_the_cream_cheese_in_the_bowl: changed goal `wine bottle -> bowl` - no demo
- put_the_wine_bottle_on_the_rack: changed goal `cream cheese -> rack` - no demo

## 3. Forgetting: original tasks with the original instruction (10 initial states per task)

               original model     RWR round 1
suite                                        
libero_goal    96.0 % (n=100)  99.0 % (n=100)
libero_object  99.0 % (n=100)  98.0 % (n=100)

Per task, successes of 10:

                                                                        original model  RWR round 1 n (orig / RWR)
suite         task                                                                                                
libero_goal   open_the_middle_drawer_of_the_cabinet                                 10           10        10 / 10
              open_the_top_drawer_and_put_the_bowl_inside                            9           10        10 / 10
              push_the_plate_to_the_front_of_the_stove                              10           10        10 / 10
              put_the_bowl_on_the_plate                                             10           10        10 / 10
              put_the_bowl_on_the_stove                                             10           10        10 / 10
              put_the_bowl_on_top_of_the_cabinet                                     9            9        10 / 10
              put_the_cream_cheese_in_the_bowl                                      10           10        10 / 10
              put_the_wine_bottle_on_the_rack                                        8           10        10 / 10
              put_the_wine_bottle_on_top_of_the_cabinet                             10           10        10 / 10
              turn_on_the_stove                                                     10           10        10 / 10
libero_object pick_up_the_alphabet_soup_and_place_it_in_the_basket                  10           10        10 / 10
              pick_up_the_bbq_sauce_and_place_it_in_the_basket                      10           10        10 / 10
              pick_up_the_butter_and_place_it_in_the_basket                         10           10        10 / 10
              pick_up_the_chocolate_pudding_and_place_it_in_the_basket              10           10        10 / 10
              pick_up_the_cream_cheese_and_place_it_in_the_basket                   10            9        10 / 10
              pick_up_the_ketchup_and_place_it_in_the_basket                        10            9        10 / 10
              pick_up_the_milk_and_place_it_in_the_basket                           10           10        10 / 10
              pick_up_the_orange_juice_and_place_it_in_the_basket                   10           10        10 / 10
              pick_up_the_salad_dressing_and_place_it_in_the_basket                 10           10        10 / 10
              pick_up_the_tomato_sauce_and_place_it_in_the_basket                    9           10        10 / 10

## 4. Position generalisation groundwork (Object suite)

Placement generator: valid placements per distance bin (instructed object moved to distance d from its own training position; checks: table area, >= 8.5 cm from other objects, in the camera image, stable after the 30 wait steps):

       requested  valid  swapped  mean_dist_cm
bin                                           
0-5           40     40       36           2.8
5-10          40     40       18           8.2
10-15         40     40       17          12.1
15-20         40     40       20          17.6
20-25         40     40       24          22.5
25-30         40     40       23          27.4

original model: first object touched by distance bin (Object suite, changed instruction):

        n instructed_first original_first other_first none changed_goal_success original_task_done
bin                                                                                               
0-5    40             85.0           10.0         0.0  5.0                 75.0               10.0
5-10   40             42.5           40.0        15.0  2.5                 27.5               32.5
10-15  40             10.0           57.5        32.5  0.0                  5.0               62.5
15-20  40              5.0           55.0        40.0  0.0                  7.5               52.5
20-25  40              5.0           60.0        35.0  0.0                  5.0               57.5
25-30  40              2.5           57.5        40.0  0.0                  0.0               60.0

original model: instructed object touched first, per condition and bin (count):

bin                                                       0-5  5-10  10-15  15-20  20-25  25-30
task                                                                                           
pick_up_the_alphabet_soup_and_place_it_in_the_basket        3     0      0      1      2      0
pick_up_the_bbq_sauce_and_place_it_in_the_basket            1     3      1      0      0      0
pick_up_the_butter_and_place_it_in_the_basket               4     0      0      0      0      0
pick_up_the_chocolate_pudding_and_place_it_in_the_basket    3     1      0      0      0      0
pick_up_the_cream_cheese_and_place_it_in_the_basket         4     4      3      1      0      1
pick_up_the_ketchup_and_place_it_in_the_basket              4     2      0      0      0      0
pick_up_the_milk_and_place_it_in_the_basket                 4     1      0      0      0      0
pick_up_the_orange_juice_and_place_it_in_the_basket         4     3      0      0      0      0
pick_up_the_salad_dressing_and_place_it_in_the_basket       3     2      0      0      0      0
pick_up_the_tomato_sauce_and_place_it_in_the_basket         4     1      0      0      0      0

weak injection (amp 2 + location 3): first object touched by distance bin (Object suite, changed instruction):

       n instructed_first original_first other_first  none changed_goal_success original_task_done
bin                                                                                               
0-5   40            100.0            0.0         0.0   0.0                 90.0                2.5
5-10  40             45.0           17.5        27.5  10.0                 40.0               15.0

weak injection (amp 2 + location 3): instructed object touched first, per condition and bin (count):

bin                                                       0-5  5-10
task                                                               
pick_up_the_alphabet_soup_and_place_it_in_the_basket        4     0
pick_up_the_bbq_sauce_and_place_it_in_the_basket            4     2
pick_up_the_butter_and_place_it_in_the_basket               4     2
pick_up_the_chocolate_pudding_and_place_it_in_the_basket    4     1
pick_up_the_cream_cheese_and_place_it_in_the_basket         4     2
pick_up_the_ketchup_and_place_it_in_the_basket              4     2
pick_up_the_milk_and_place_it_in_the_basket                 4     2
pick_up_the_orange_juice_and_place_it_in_the_basket         4     2
pick_up_the_salad_dressing_and_place_it_in_the_basket       4     4
pick_up_the_tomato_sauce_and_place_it_in_the_basket         4     1

## 5. GRPO smoke test

GRPO smoke test: task put_the_wine_bottle_on_the_rack, 60 iterations, group = 3 on-policy + 3 off-policy (injection), 2 of 10 denoising steps per trajectory with gradients, SDE a = 0.7
time per iteration: 3.9 s (total 236 s); peak GPU memory 55.1 GB
loss first half 0.0446 -> second half 0.0445
on-policy reward first half 0.129 -> second half 1.612 (off-policy 2.626 -> 2.752); reward std within group 0.928
importance ratio mean 0.9988, range 0.9907 - 1.0001; grad norm 0.003

        sec  peak_mem_gb   loss  reward_on  reward_off  ratio_mean  grad_norm
iter                                                                         
0     5.378       46.693  0.045     -0.616       2.746       0.999      0.003
6     3.769       55.143  0.045     -0.431       2.471       0.999      0.002
12    3.948       55.143  0.045     -0.139       2.890       0.998      0.002
18    3.803       55.143  0.044     -0.385       2.333       0.997      0.002
24    3.991       55.143  0.045      1.234       2.642       0.999      0.001
30    3.894       55.143  0.045      1.184       2.774       0.999      0.002
36    3.784       55.143  0.046      0.454       2.667       0.998      0.002
42    3.770       55.143  0.045      1.335       2.979       0.999      0.001
48    4.025       55.143  0.045      1.526       2.625       0.999      0.001
54    3.894       55.143  0.044      2.349       2.720       0.999      0.001

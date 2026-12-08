# N4 · 기본과 두 attention 개입의 물리 롤아웃

원저자의 공개 회차별 원장에서 집계했다. 각 조건·시드를 위한 별도 원시 영상/NPZ는 이 배포에 없다. 정책 열은 차례로 **지시 대상 첫 2cm 이동 · 공식 성공**이다. 원래 과제 식별자로 CSV를 필터하면 다섯 시작의 원래 행이 나온다.

| 원장 task 필터 | 실제 지시 물체·도착지 | 기본 | 전역+2·주변+3 | 전역+5 |
| --- | --- | --- | --- | --- |
| `push_the_plate_to_the_front_of_the_stove` | cream_cheese_1 → main_table_stove_front_region | 1/5 · 0/5 | 4/5 · 0/5 | 4/5 · 0/5 |
| `put_the_bowl_on_the_plate` | wine_bottle_1 → plate_1 | 5/5 · 1/5 | 5/5 · 0/5 | 5/5 · 0/5 |
| `put_the_bowl_on_the_stove` | plate_1 → flat_stove_1_cook_region | 0/5 · 0/5 | 3/5 · 0/5 | 3/5 · 0/5 |
| `put_the_bowl_on_top_of_the_cabinet` | plate_1 → wooden_cabinet_1_top_side | 0/5 · 0/5 | 5/5 · 0/5 | 5/5 · 0/5 |
| `put_the_cream_cheese_in_the_bowl` | wine_bottle_1 → akita_black_bowl_1 | 5/5 · 0/5 | 5/5 · 0/5 | 5/5 · 0/5 |
| `put_the_wine_bottle_on_the_rack` | cream_cheese_1 → wine_rack_1_top_region | 0/5 · 0/5 | 5/5 · 0/5 | 5/5 · 0/5 |
| `pick_up_the_alphabet_soup_and_place_it_in_the_basket` | cream_cheese_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 3/5 · 2/5 |
| `pick_up_the_bbq_sauce_and_place_it_in_the_basket` | ketchup_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_butter_and_place_it_in_the_basket` | orange_juice_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_chocolate_pudding_and_place_it_in_the_basket` | salad_dressing_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_cream_cheese_and_place_it_in_the_basket` | alphabet_soup_1 → basket_1_contain_region | 5/5 · 5/5 | 5/5 · 5/5 | 0/5 · 0/5 |
| `pick_up_the_ketchup_and_place_it_in_the_basket` | milk_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_milk_and_place_it_in_the_basket` | butter_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_orange_juice_and_place_it_in_the_basket` | chocolate_pudding_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_salad_dressing_and_place_it_in_the_basket` | tomato_sauce_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |
| `pick_up_the_tomato_sauce_and_place_it_in_the_basket` | bbq_sauce_1 → basket_1_contain_region | 0/5 · 0/5 | 0/5 · 0/5 | 0/5 · 0/5 |

**공개 원장·비교 자료**

- [원저자 실측 원장](../inject_rows_inits0-4.csv)
- [원저자 보고서](../inject_report_inits0-4.txt)

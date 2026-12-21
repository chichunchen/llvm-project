! RUN: %flang_fc1 -fopenmp -fopenmp-version=52 -emit-hlfir %s -o - \
! RUN:   | FileCheck %s

! A mapped variable in the target region must resolve to its enclosing
! declaration in the fallback body.
! CHECK-LABEL: func.func @_QPrt_body(
! CHECK: %[[X:.*]]:2 = hlfir.declare {{.*}}uniq_name = "_QFrt_bodyEx"
! CHECK: fir.if
! CHECK: %[[MAP:.*]] = omp.map.info var_ptr(%[[X]]#1
! CHECK: omp.target {{.*}}%[[MAP]] -> %[[ARG:[a-zA-Z0-9_]+]]
! CHECK: %[[LOCAL:.*]]:2 = hlfir.declare %[[ARG]]
! CHECK: fir.load %[[LOCAL]]#0
! CHECK: hlfir.assign {{.*}} to %[[LOCAL]]#0
! CHECK: omp.terminator
! CHECK: } else {
! CHECK: fir.load %[[X]]#0
! CHECK: hlfir.assign {{.*}} to %[[X]]#0
subroutine rt_body(flag, x)
  logical :: flag
  integer :: x
  !$omp begin metadirective &
  !$omp& when(user={condition(flag)}: target) otherwise(nothing)
    x = x + 1
  !$omp end metadirective
end subroutine

! A later selector must also use the enclosing declaration, even when
! the target body does not reference the selector variable.
! CHECK-LABEL: func.func @_QPrt_condition(
! CHECK: %[[OTHER:.*]]:2 = hlfir.declare {{.*}}uniq_name = "{{.*}}Eother"
! CHECK: fir.if
! CHECK: omp.target
! CHECK: fir.call @_QPfoo()
! CHECK: omp.terminator
! CHECK: } else {
! CHECK: %[[LOAD:.*]] = fir.load %[[OTHER]]#0
! CHECK: %[[COND:.*]] = fir.convert %[[LOAD]] : (!fir.logical<4>) -> i1
! CHECK: fir.if %[[COND]] {
! CHECK: omp.parallel
! CHECK: fir.call @_QPfoo()
! CHECK: } else {
! CHECK: fir.call @_QPfoo()
subroutine rt_condition(flag, other)
  logical :: flag, other
  !$omp begin metadirective &
  !$omp& when(user={condition(flag)}: target) &
  !$omp& when(user={condition(other)}: parallel) otherwise(nothing)
    call foo()
  !$omp end metadirective
end subroutine

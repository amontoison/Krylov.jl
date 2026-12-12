! krylov_module.f90: Fortran module for Krylov.jl 0.10.12.
!
! SPDX-License-Identifier: MPL-2.0
! Copyright (c) 2015-present: Alexis Montoison, Dominique Orban, and other contributors
!
! Compile this file once, with krylov.f90 in the include path, then `use krylov`:
!
!   program my_program
!     use iso_c_binding
!     use krylov
!     implicit none
!     ...
!   end program my_program
!
! Documentation: https://jso.dev/Krylov.jl/dev/interfaces/overview/

module krylov
  use iso_c_binding
  implicit none
  include 'krylov.f90'
end module krylov

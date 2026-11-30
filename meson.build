project(
  'fftfit',
  'c',
  'fortran',
  version: run_command(
    'python3', '-m', 'setuptools_scm',
    check: true,
  ).stdout().strip(),
  license: 'GPL-2.0',
  meson_version: '>=1.1.0',
  default_options: ['warning_level=1', 'buildtype=release'],
)

py = import('python').find_installation(pure: false)
py_dep = py.dependency()

# NumPy and f2py headers. Run from outside the source tree so that a local
# directory can never shadow the installed numpy package.
incdir_numpy = run_command(
  py,
  ['-c', 'import os; os.chdir(".."); import numpy; print(numpy.get_include())'],
  check: true,
).stdout().strip()

incdir_f2py = run_command(
  py,
  ['-c', 'import os; os.chdir(".."); import numpy.f2py; print(numpy.f2py.get_include())'],
  check: true,
).stdout().strip()

inc_np = include_directories(incdir_numpy, incdir_f2py)
fortranobject_c = incdir_f2py / 'fortranobject.c'

# The legacy fixed-form sources trigger lots of harmless conversion warnings.
ff = meson.get_compiler('fortran')
if ff.has_argument('-Wno-conversion')
  add_project_arguments('-Wno-conversion', language: 'fortran')
endif

# Do not fuse multiplies and adds into FMA instructions. gfortran does so by
# default on e.g. arm64 (Apple Silicon), which changes the single-precision
# rounding enough to flip which harmonics count as significant (ngood), and so
# breaks agreement with the reference results from PRESTO's Fortran.
if ff.has_argument('-ffp-contract=off')
  add_project_arguments('-ffp-contract=off', language: 'fortran')
endif

subdir('src/fftfit')

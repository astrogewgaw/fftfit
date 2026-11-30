kernels_source = custom_target(
  '_kernelsmodule.c',
  input: ['_kernels.pyf'],
  output: ['_kernelsmodule.c'],
  command: [py, '-m', 'numpy.f2py', '@INPUT@', '--build-dir', '@OUTDIR@'],
)

py.extension_module(
  '_kernels',
  [
    kernels_source,
    fortranobject_c,
    'brent.f',
    'cprof.f',
    'fccf.f',
    'ffft.f',
    'fftfit.f',
  ],
  include_directories: inc_np,
  c_args: ['-Wno-unused-variable'],
  dependencies: py_dep,
  link_language: 'fortran',
  subdir: 'fftfit',
  install: true,
)

py.install_sources(
  ['__init__.py', 'core.py'],
  subdir: 'fftfit',
)

#include "asgard_test_macros.hpp"

using namespace asgard;

void new_prog_opts() {
  {
    current_test name_("no opts");
    prog_opts prog(vecstrview({""}));
    tassert(not prog.show_help);
  }{
    current_test name_("no help");
    prog_opts prog(vecstrview({"", "--help"}));
    tassert(prog.show_help);
    tassert(prog_opts(vecstrview({"", "-?"})).show_help);
    tassert(prog_opts(vecstrview({"", "-h"})).show_help);
    tassert(prog_opts(vecstrview({"", "--help"})).show_help);
    tassert(prog_opts(vecstrview({"", "-help"})).show_help);
    tassert(prog_opts(vecstrview({"", "help"})).show_help);
    tassert(prog_opts(vecstrview({"", "version"})).show_version);
    tassert(prog_opts(vecstrview({"", "-version"})).show_version);
    tassert(prog_opts(vecstrview({"", "--version"})).show_version);
    tassert(prog_opts(vecstrview({"", "-memusage"})).show_memusage);
    tassert(prog_opts(vecstrview({"", "-mem"})).show_memusage);
  }{
    current_test name_("-step-method");
    terror_message(prog_opts(vecstrview({"exe", "-step-method"})),
                   "-step-method must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-s", "dummy"})),
                   "invalid value for -s, see exe -help");

    tassert(prog_opts(vecstrview({"exe", "-s", "steady"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "steady"})).step_method.value() == time_method::steady);
    tassert(prog_opts(vecstrview({"exe", "-s", "fe"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "fe"})).step_method.value() == time_method::forward_euler);
    tassert(prog_opts(vecstrview({"exe", "-s", "forward-euler"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "forward-euler"})).step_method.value() == time_method::forward_euler);
    tassert(prog_opts(vecstrview({"exe", "-s", "rk2"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "rk2"})).step_method.value() == time_method::rk2);
    tassert(prog_opts(vecstrview({"exe", "-s", "rk3"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "rk3"})).step_method.value() == time_method::rk3);
    tassert(prog_opts(vecstrview({"exe", "-s", "rk4"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "rk4"})).step_method.value() == time_method::rk4);
    tassert(prog_opts(vecstrview({"exe", "-s", "cn"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "cn"})).step_method.value() == time_method::cn);
    tassert(prog_opts(vecstrview({"exe", "-s", "crank-nicolson"})).step_method.value() == time_method::cn);
    tassert(prog_opts(vecstrview({"exe", "-s", "be"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "be"})).step_method.value() == time_method::back_euler);
    tassert(prog_opts(vecstrview({"exe", "-s", "backward-euler"})).step_method.value() == time_method::back_euler);
    tassert(prog_opts(vecstrview({"exe", "-s", "imex1"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "imex1"})).step_method.value() == time_method::imex1);
    tassert(prog_opts(vecstrview({"exe", "-s", "imex2"})).step_method);
    tassert(prog_opts(vecstrview({"exe", "-s", "imex2"})).step_method.value() == time_method::imex2);
  }{
    current_test name_("-grid");
    tassert(prog_opts(vecstrview({"exe", "-grid", "sparse"})).grid);
    tassert(prog_opts(vecstrview({"exe", "-grid", "sparse"})).grid.value() == grid_type::sparse);
    tassert(prog_opts(vecstrview({"exe", "-g", "dense"})).grid.value() == grid_type::dense);
    tassert(prog_opts(vecstrview({"exe", "-g", "mix", "1"})).grid.value() == grid_type::mixed);
    tassert(prog_opts(vecstrview({"exe", "-g", "mixed", "2"})).grid.value() == grid_type::mixed);
    tassert(prog_opts(vecstrview({"exe", "-g", "mixed2"})).grid);
    tassert(prog_opts(vecstrview({"exe", "-g", "mixed2"})).grid.value() == grid_type::mixed);
    tassert(prog_opts(vecstrview({"exe", "-g", "mixed3"})).mgrid_group.value() == 3);
    prog_opts opts(vecstrview({"exe", "-g", "mixed", "2"}));
    tassert(opts.mgrid_group);
    tassert(opts.mgrid_group.value() == 2);
    terror_message(prog_opts(vecstrview({"exe", "-g"})),
                   "-g must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-g", "dummy"})),
                   "invalid value for -g, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-g", "mix"})),
                   "missing mixed grid number, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-g", "mix", "novalue"})),
                   "invalid value for mix, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-g", "mix", "9100100100"})),
                   "invalid value for mix, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-g", "mixed-noval"})),
                   "invalid value for -g, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-g", "mixed9100100100"})),
                   "invalid value for -g, see exe -help");
    prog_opts opts3(vecstrview({"exe", "-g", "sparse"}));
    tassert(not opts3.mgrid_group);
  }{
    current_test name_("-start-levels");
    prog_opts prog(vecstrview({"", "-start-levels", "3 4"}));
    tassert(not prog.start_levels.empty());
    tassert(prog.start_levels.size() == 2);
    auto const &arr = prog.start_levels;
    tassert(arr[0] == 3);
    tassert(arr[1] == 4);
    terror_message(prog_opts(vecstrview({"exe", "-l"})),
                   "-l must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-l", "\"\""})),
                   "invalid value for -l, see exe -help");
    // the test checks if guard agains overflor over max_num_dimensions
    // must be updated if we ever go above 6 dimensions
    terror_message(prog_opts(vecstrview({"exe", "-l", "1 1 1 1 1 1 1"})),
                   "invalid value for -l, see exe -help");
  }{
    current_test name_("-max-levels");
    prog_opts prog(vecstrview({"", "-max-levels", "9 8 3"}));
    tassert(not prog.max_levels.empty());
    tassert(prog.max_levels.size() == 3);
    auto const &arr = prog.max_levels;
    tassert(arr[0] == 9);
    tassert(arr[1] == 8);
    tassert(arr[2] == 3);
    terror_message(prog_opts(vecstrview({"exe", "-m"})),
                   "-m must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-m", "\"\""})),
                   "invalid value for -m, see exe -help");
  }{

    prog_opts prog(vecstrview({"", "-degree", "2"}));
    tassert(prog.degree);
    tassert(prog.degree.value() == 2);
    terror_message(prog_opts(vecstrview({"exe", "-d"})),
                   "-d must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-d", "dummy"})),
                   "invalid value for -d, see exe -help");
    // checks for out-of-range overflow
    terror_message(prog_opts(vecstrview({"exe", "-d", "8100100100"})),
                   "invalid value for -d, see exe -help");
  }{
    current_test name_("-num_steps");
    prog_opts prog(vecstrview({"", "-num-steps", "2"}));
    tassert(prog.num_time_steps);
    tassert(prog.num_time_steps.value() == 2);
    terror_message(prog_opts(vecstrview({"exe", "-n"})),
                   "-n must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-num-steps", "dummy"})),
                   "invalid value for -num-steps, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-num-steps", "10100100100"})),
                   "invalid value for -num-steps, see exe -help");
  }{
    current_test name_("-dt");
    prog_opts prog(vecstrview({"", "-dt", "0.5"}));
    tassert(prog.dt);
    tassert(prog.dt.value() == 0.5);
    tassert(prog_opts(vecstrview({"exe", "-dt", "0.1"})).dt);
    terror_message(prog_opts(vecstrview({"exe", "-dt"})),
                   "-dt must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-dt", "dummy"})),
                   "invalid value for -dt, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-dt", "7.E+310"})),
                   "invalid value for -dt, see exe -help");
  }{
    current_test name_("-time");
    prog_opts prog(vecstrview({"", "-time", "2.5"}));
    tassert(prog.stop_time);
    tassert(prog.stop_time.value() == 2.5);
    tassert(prog_opts(vecstrview({"exe", "-t", "0.1"})).stop_time);
    terror_message(prog_opts(vecstrview({"exe", "-time"})),
                   "-time must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-t", "dummy"})),
                   "invalid value for -t, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-t", "7.E+310"})),
                   "invalid value for -t, see exe -help");
  }{
    current_test name_("-adapt-abs");
    prog_opts prog(vecstrview({"", "-adapt", "0.5"}));
    tassert(prog.adapt_threshold);
    tassert(prog.adapt_threshold.value() == 0.5);
    tassert(prog_opts(vecstrview({"exe", "-adapt-abs", "0.1"})).adapt_threshold);
    tassert(prog_opts(vecstrview({"exe", "-a", "0.1"})).adapt_threshold);
    tassert(prog_opts(vecstrview({"exe", "-aa", "0.1"})).adapt_threshold);
    tassert(not prog_opts(vecstrview({"exe", "-adapt", "0.1", "-noadapt"})).adapt_threshold);
    terror_message(prog_opts(vecstrview({"exe", "-a"})),
                   "-a must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-adapt", "dummy"})),
                   "invalid value for -adapt, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-adapt", "7.E+310"})),
                   "invalid value for -adapt, see exe -help");
  }{
    current_test name_("-adapt-rel");
    prog_opts prog(vecstrview({"", "-adapt-rel", "0.5"}));
    tassert(prog.adapt_relative);
    tassert(prog.adapt_relative.value() == 0.5);
    tassert(prog_opts(vecstrview({"exe", "-ar", "0.1"})).adapt_relative);
    tassert(not prog_opts(vecstrview({"exe", "-ar", "0.1", "-noadapt"})).adapt_relative);
    terror_message(prog_opts(vecstrview({"exe", "-ar"})),
                   "-ar must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-adapt-rel", "dummy"})),
                   "invalid value for -adapt-rel, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-adapt-rel", "7.E+310"})),
                   "invalid value for -adapt-rel, see exe -help");
  }{
    current_test name_("-solver");
    prog_opts prog(vecstrview({"", "-solver", "direct"}));
    tassert(prog.solver);
    tassert(prog.solver.value() == solver_method::direct);
    tassert(prog_opts(vecstrview({"exe", "-sv", "cg"})).solver.value() == solver_method::cg);
    tassert(prog_opts(vecstrview({"exe", "-sv", "gmres"})).solver.value() == solver_method::gmres);
    tassert(prog_opts(vecstrview({"exe", "-solver", "bicgstab"})).solver.value() == solver_method::bicgstab);
    terror_message(prog_opts(vecstrview({"exe", "-solver"})),
                   "-solver must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-solver", "dummy"})),
                   "invalid value for -solver, see exe -help");

    prog = prog_opts(vecstrview({"", "-dt", "0.1"}));
    tassert(not prog.solver);
    prog.force_solver(solver_method::gmres);
    tassert(prog.solver);
    tassert(*prog.solver == solver_method::gmres);
  }{
    current_test name_("-isolve_tol");
    prog_opts prog(vecstrview({"", "-isolve-tol", "0.25"}));
    tassert(prog.isolver_tolerance);
    tassert(prog.isolver_tolerance.value() == 0.25);
    tassert(prog_opts(vecstrview({"exe", "-ist", "0.1"})).isolver_tolerance);
    tassert(prog_opts(vecstrview({"exe", "-isolve-tol", "0.01"})).isolver_tolerance.value() < 0.02);
    terror_message(prog_opts(vecstrview({"exe", "-isolve-tol"})),
                   "-isolve-tol must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-ist", "dummy"})),
                   "invalid value for -ist, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-ist", "7.E+310"})),
                   "invalid value for -ist, see exe -help");
  }{
    current_test name_("-isolve_iter");
    prog_opts prog(vecstrview({"", "-isolve-iter", "100"}));
    tassert(prog.isolver_iterations);
    tassert(prog.isolver_iterations.value() == 100);
    terror_message(prog_opts(vecstrview({"exe", "-isolve-iter"})),
                   "-isolve-iter must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-isi", "dummy"})),
                   "invalid value for -isi, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-isi", "8100100100"})),
                   "invalid value for -isi, see exe -help");
  }{
    current_test name_("-isolve_inner");
    prog_opts prog(vecstrview({"", "-isolve-inner", "200"}));
    tassert(prog.isolver_inner_iterations);
    tassert(prog.isolver_inner_iterations.value() == 200);
    terror_message(prog_opts(vecstrview({"exe", "-isolve-inner"})),
                   "-isolve-inner must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-isn", "dummy"})),
                   "invalid value for -isn, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-isn", "8100100100"})),
                   "invalid value for -isn, see exe -help");
  }{
    current_test name_("-precon");
    prog_opts prog(vecstrview({"", "-precon", "none"}));
    tassert(prog.precon);
    tassert(prog.precon.value() == precon_method::none);
    tassert(prog_opts(vecstrview({"exe", "-precon", "jacobi"})).precon);
    tassert(prog_opts(vecstrview({"exe", "-pc", "jacobi"})).precon.value() == precon_method::jacobi);
    terror_message(prog_opts(vecstrview({"exe", "-precon"})),
                   "-precon must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-pc", "dummy"})),
                   "invalid value for -pc, see exe -help");
  }{
    current_test name_("-poisson_tol");
    prog_opts prog(vecstrview({"", "-poisson-tol", "0.25"}));
    tassert(prog.poisson_tolerance);
    tassert(prog.poisson_tolerance.value() == 0.25);
    tassert(prog_opts(vecstrview({"exe", "-ptol", "0.1"})).poisson_tolerance);
    tassert(prog_opts(vecstrview({"exe", "-poisson-tol", "0.01"})).poisson_tolerance.value() < 0.02);
    terror_message(prog_opts(vecstrview({"exe", "-poisson-tol"})),
                   "-poisson-tol must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-ptol", "dummy"})),
                   "invalid value for -ptol, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-ptol", "7.E+310"})),
                   "invalid value for -ptol, see exe -help");
  }{
    current_test name_("-poisson_iter");
    prog_opts prog(vecstrview({"", "-poisson-iter", "100"}));
    tassert(prog.poisson_iterations);
    tassert(prog.poisson_iterations.value() == 100);
    terror_message(prog_opts(vecstrview({"exe", "-poisson-iter"})),
                   "-poisson-iter must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-piter", "dummy"})),
                   "invalid value for -piter, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-piter", "8100100100"})),
                   "invalid value for -piter, see exe -help");
  }{
    current_test name_("-poisson_precon");
    prog_opts prog(vecstrview({"", "-poisson-precon", "none"}));
    tassert(prog.poisson_precon);
    tassert(prog.poisson_precon.value() == precon_method::none);
    tassert(prog_opts(vecstrview({"exe", "-poisson-precon", "jacobi"})).poisson_precon);
    tassert(prog_opts(vecstrview({"exe", "-ppc", "jacobi"})).poisson_precon.value() == precon_method::jacobi);
    terror_message(prog_opts(vecstrview({"exe", "-poisson-precon"})),
                   "-poisson-precon must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-ppc", "dummy"})),
                   "invalid value for -ppc, see exe -help");
  }{
    current_test name_("-title");
    prog_opts prog(vecstrview({"", "-title", "mypde"}));
    tassert(not prog.title.empty());
    tassert(prog.title == "mypde");
    terror_message(prog_opts(vecstrview({"exe", "-title"})),
                   "-title must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-title", ""})),
                   "invalid value for -title, see exe -help");
    prog.set_default_title("otherpde");
    tassert(prog.title == "mypde");

    prog_opts prog2(vecstrview({"", "-title", "continuity-6"}));
    tassert(not prog2.title.empty());
    tassert(prog2.title == "continuity-6");

    prog_opts prog3(vecstrview({"exe",}));
    tassert(prog3.title.empty());
    prog3.set_default_title("something");
    tassert(prog3.title == "something");
  }{
    current_test name_("-subtitle");
    prog_opts prog(vecstrview({"", "-subtitle", "mypde-variant"}));
    tassert(not prog.subtitle.empty());
    tassert(prog.subtitle == "mypde-variant");
    terror_message(prog_opts(vecstrview({"exe", "-subtitle"})),
                   "-subtitle must be followed by a value, see exe -help");
    tassert(prog_opts(vecstrview({"exe", "-subtitle", "dummy", "-subtitle", ""})).subtitle.empty());
  }{
    current_test name_("-verbosity");
    prog_opts prog(vecstrview({"", "-verbosity", "0"}));
    tassert(prog.verbosity);
    tassert(prog.verbosity.value() == verbosity_level::quiet);
    terror_message(prog_opts(vecstrview({"exe", "-verbosity"})),
                   "-verbosity must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-verbosity", "wrong"})),
                   "invalid value for -verbosity, see exe -help");
    tassert(prog_opts(vecstrview({"exe", "-verbosity", "1"})).verbosity.value() == verbosity_level::low);
    tassert(prog_opts(vecstrview({"exe", "-vv", "high"})).verbosity.value() == verbosity_level::high);
  }{
    current_test name_("-outfile");
    prog_opts prog(vecstrview({"", "-outfile", "some-file"}));
    tassert(not prog.outfile.empty());
    tassert(prog.outfile == "some-file");
    terror_message(prog_opts(vecstrview({"exe", "-of"})),
                        "-of must be followed by a value, see exe -help");
    tassert(prog_opts(vecstrview({"exe", "-outfile", "dummy", "-of", ""})).subtitle.empty());
  }{
    current_test name_("-restart");
    prog_opts prog(vecstrview({"", "-restart", "some-file"}));
    tassert(not prog.restart_file.empty());
    tassert(prog.restart_file == "some-file");
    terror_message(prog_opts(vecstrview({"exe", "-restart"})),
                        "-restart must be followed by a value, see exe -help");
  }{
    current_test name_("-view");
    prog_opts prog(vecstrview({"", "-view", "some-view"}));
    tassert(not prog.default_plotter_view.empty());
    tassert(prog.default_plotter_view == "some-view");
    terror_message(prog_opts(vecstrview({"exe", "-view"})),
                   "-view must be followed by a value, see exe -help");
  }{
    current_test name_("file_required");
    terror_message(prog_opts(vecstrview({"exe", "-ist", "0.1"})).file_required<int>("none"),
                   "missing an input file with required entry 'none'");
  }{
    current_test name_("extra_cli_value_group");
    prog_opts options(vecstrview({"exe", "-nu", "42", "-test"}));
    auto nu = options.extra_cli_value_group<double>({"-nu",});
    tassert((std::is_same_v<decltype(nu), std::optional<double>>));
    tassert(nu.value_or(0) == 42.0);
    tassert(options.has_cli_entry("-test"));

    options.throw_if_argv_not_in({"-test", }, {"-nu",}); // should not throw
    terror_message(options.throw_if_argv_not_in({"-test", }, {}),
                   "unknown command line argument(s) encountered\n-nu\n42");
  }{
    current_test name_("make_opts");
    prog_opts const null_opts;
    tassert(null_opts.start_levels.empty());
    tassert(not null_opts.solver);
    prog_opts const parsed = make_opts("-l 5 -sv gmres");
    tassert(not parsed.start_levels.empty());
    tassert(parsed.start_levels.size() == 1 and parsed.start_levels[0] == 5);
    tassert(parsed.solver.value_or(solver_method::direct) == solver_method::gmres);
  }{
    // print options, human readable, ensure no crash but not double-checking
    current_test name_("human readable opts");

    std::stringstream ss;
    prog_opts(vecstrview(
      {"exe", "-title", "title", "-subtitle", "sub", "-d", "3",
       "-g", "mixed2", "-l", "4", "-m", "6", "-a", "1.E-3", "-ar", "1.E-3",
       "-s", "rk2", "-t", "10", "-dt", "1.E-2", "-n", "100", "-restart", "file"
      })).print_options(ss);

    prog_opts opts2(vecstrview({"exe", "-g", "sparse", "-s", "rk2"}));
    opts2.default_stop_time = 7;
    opts2.print_options(ss);

    prog_opts opts3(vecstrview({"exe", "-g", "full", "-a", "1.E-3"}));
    opts3.print_options(ss);
  }
}

void input_files() {
  {
    current_test name_("test_input1.txt");

    prog_opts prog(vecstrview({"", "-l", "3", "-if", "test_input1.txt"}));
    tassert(not prog.start_levels.empty());
    tassert(prog.start_levels[0] == 5);
    tassert(prog.adapt_threshold);
    tassert(prog.adapt_threshold.value() == 0.125);
    tassert(prog.grid);
    tassert(prog.grid.value() == grid_type::dense);
    tassert(prog.step_method);
    tassert(prog.step_method.value() == time_method::rk4);

    tassert(not prog.file_value<int>("missing"));
    auto bbool = prog.file_value<bool>("bb1");
    static_assert(std::is_same_v<decltype(bbool), std::optional<bool>>);
    tassert(bbool);
    tassert(bbool.value());
    auto iint = prog.file_value<int>("some_int");
    static_assert(std::is_same_v<decltype(iint), std::optional<int>>);
    tassert(iint);
    tassert(iint.value() == 8);

    tassert(prog.file_required<bool>("bb1"));
    tassert(prog.file_required<int>("some_int") == 8);

    terror_message(prog.file_required<std::string>("none"),
                   "file 'test_input1.txt' is missing required entry 'none'");

    prog_opts prog2(vecstrview({"", "-infile", "test_input1.txt", "-l", "3"}));
    tassert(not prog2.start_levels.empty());
    tassert(prog2.start_levels[0] == 3);
  }
  {
    current_test name_("test_input2.txt");
    prog_opts prog(vecstrview({"", "-if", "test_input2.txt"}));
    tassert(prog.start_levels.size() == 4);
    tassert(prog.start_levels[0] ==  9);
    tassert(prog.start_levels[1] == 11);
    tassert(prog.start_levels[2] ==  1);
    tassert(prog.start_levels[3] == 88);
    tassert(prog.title == "some long title");
    tassert(prog.subtitle == "short title");

    auto dbl = prog.file_value<double>("v_thermal");
    static_assert(std::is_same_v<decltype(dbl), std::optional<double>>);
    tassert(dbl);
    tassert(dbl.value() == 0.5);

    auto flt = prog.file_value<float>("half percent");
    static_assert(std::is_same_v<decltype(flt), std::optional<float>>);
    tassert(flt);
    tassert(std::abs(flt.value() - 5.E-3) < 1.E-6);

    tassert(not prog.file_value<float>("misspelled"));

    auto name = prog.file_value<std::string>("extra name");
    static_assert(std::is_same_v<decltype(name), std::optional<std::string>>);
    tassert(!!name);
    tassert(name.value() == "some-name test");

    auto nu = prog.file_value<int>("var nu");
    static_assert(std::is_same_v<decltype(nu), std::optional<int>>);
    tassert(!!nu);
    tassert(nu.value() == 314);
  }
  {
    current_test name_("test_input1.txt -- direct read");
    prog_opts prog("test_input1.txt");
    tassert(prog.start_levels.size() == 1);
    tassert(prog.start_levels[0] == 5);
    tassert(prog.adapt_threshold);
    tassert(prog.adapt_threshold.value() == 0.125);

    auto iint = prog.file_value<int>("some_int");
    static_assert(std::is_same_v<decltype(iint), std::optional<int>>);
    tassert(iint);
    tassert(iint.value() == 8);
  }
  {
    current_test name_("input-file error checking");

    terror_message(prog_opts(vecstrview({"exe", "-if"})),
                   "-if must be followed by a value, see exe -help");
    terror_message(prog_opts(vecstrview({"exe", "-if", "test_input1.txt", "-if", "test_input2.txt"})),
                   "cannot read from two input files");
  }
}

void misc_opts()
{
  {
    current_test name_("classify steppers (explicit/implicit/imex)");

    tassert(is_explicit(time_method::rk2));
    tassert(not is_explicit(time_method::cn));
    tassert(not is_explicit(time_method::back_euler));
    tassert(not is_explicit(time_method::imex1));

    tassert(is_implicit(time_method::cn));
    tassert(not is_implicit(time_method::rk2));
    tassert(not is_implicit(time_method::steady));
    tassert(not is_implicit(time_method::imex2));

    tassert(is_imex(time_method::imex1));
    tassert(not is_imex(time_method::rk4));
    tassert(not is_imex(time_method::back_euler));
  }
  {
    current_test name_("order names");

    tassert(degree_to_string(0).find("constant") != std::string::npos);
    tassert(degree_to_string(1).find("linear") != std::string::npos);
    tassert(degree_to_string(2).find("quadratic") != std::string::npos);
    tassert(degree_to_string(3).find("cubic") != std::string::npos);
    tassert(degree_to_string(7).find("72") != std::string::npos);
  }
  {
    current_test name_("utility methods");

    prog_opts prog;
    prog.start_levels = {3, };
    prog.max_levels = {3, 4};
    tassert(prog.max_level() == 4);
    tassert(prog.max_level(dimension_id{0}) == 3);
    tassert(prog.max_level(dimension_id{1}) == 4);

    prog.default_start_levels = {3, };
    prog.start_levels.clear();
    prog.max_levels.clear();
    tassert(prog.max_level() == 3);
    tassert(prog.max_level(dimension_id{0}) == 3);
    tassert(prog.max_level(dimension_id{1}) == 3);

    prog.max_levels = {4, 3};
    tassert(prog.max_level() == 4);
    tassert(prog.max_level(dimension_id{0}) == 4);
    tassert(prog.max_level(dimension_id{1}) == 3);
  }
}

int main(int argc, char **argv) {

  libasgard_runtime running_(argc, argv);

  all_tests global_("asgard-prog-opts", " command-line args and input-files");

  new_prog_opts();
  input_files();
  misc_opts();

  return 0;
}

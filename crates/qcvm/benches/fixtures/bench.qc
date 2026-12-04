// Benchmark fixture for `benches/vm.rs`. Recompile with `fteqcc -O0` from this directory after
// editing, and commit the resulting `bench.dat`.

void() null_function = {};

// Globals provided by the host.
entity self;
float time;

.float health;
.vector origin;
.vector velocity;
.string classname;
.float nextthink;
.void() think;

float(float f) fabs = #1;

// A typical `think`: vector maths in locals, host globals, entity fields, string comparison and
// builtin calls.
void() bench_think = {
	local float i, acc;
	local vector v;

	acc = 0;
	v = '0 0 0';
	for (i = 0; i < 50; i = i + 1) {
		v = v + self.velocity * 0.01;
		acc = acc + v * '1 2 3';
		if (self.classname == "player")
			acc = acc + 1;
		if (!self.classname)
			acc = acc - 1;
	}

	self.origin = self.origin + v;
	self.health = self.health + fabs(acc) * 0.001;
	self.nextthink = time + 0.1;
	self.think = bench_think;
};

// QuakeC-to-QuakeC call overhead.
float(float n) fib = {
	if (n < 2)
		return n;
	return fib(n - 1) + fib(n - 2);
};

// Per-run overhead: a function that does almost nothing.
float() tiny = {
	return self.health;
};

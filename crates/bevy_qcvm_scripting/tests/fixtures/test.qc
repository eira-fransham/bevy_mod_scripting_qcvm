// Test fixture for `bevy_qcvm_scripting`. Recompile with `fteqcc -O0` from this directory after
// editing, and commit the resulting `test.dat`.

// The tests store `self` and `time` in the host (see `QcVmConfig::host_globals`).
entity self;
float time;

.float health;
.vector origin;
.float frame;
.float nextthink;
.void() think;

float(float a, float b) add = #1;
void(string a, string b, string c) record_strings = #2;
float(...) count_args = #3;
string(...) concat = #4;
entity() spawn = #5;
void(entity e) remove = #6;
vector(vector v) double_vec = #7;
float(entity e) entity_health = #8;
void(void(float x) f, float x) callback = #9;
float(entity e) maybe_removed = #10;
float(float x) host_reenter = #11;
string(float f) ftos = #12;
entity() foreign = #13;

float last;

float() test_add = {
	return add(2, 3);
};

void() test_strings = {
	record_strings("hello", ftos(4), "");
};

float() test_count_args = {
	return count_args(1, '1 2 3', "three");
};

string() test_concat = {
	return concat("a", "b", "c");
};

vector() test_double_vec = {
	return double_vec('1 2 3');
};

float() test_fields = {
	self.health = 10;
	self.origin = '1 2 3';
	self.origin_y = 5;
	return self.health + self.origin_y + time;
};

float() test_spawn = {
	local entity e;
	e = spawn();
	e.health = 5;
	return entity_health(e);
};

void(float x) set_last = {
	last = x;
};

float() get_last = {
	return last;
};

void() test_callback = {
	callback(set_last, 7);
};

float(float x) double_it = {
	return x * 2;
};

float(float x) test_reenter = {
	return host_reenter(x) + 1;
};

float() test_removed = {
	local entity e;
	e = spawn();
	remove(e);
	return entity_health(e) + maybe_removed(e) + e.health;
};

entity() test_foreign = {
	return foreign();
};

float(entity e) health_of = {
	return e.health;
};

void() frame2 = {};

void() frame1 = [1, frame2] {};

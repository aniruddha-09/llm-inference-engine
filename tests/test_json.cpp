#include "json.h"
#include "test.h"

using engine::Json;

TEST("json: values, nesting and escapes") {
  const Json j = Json::parse(R"( {"a": [1, -2.5e1, true, null], "b": {"c": "x\n\u00e9\ud83d\ude00"}} )");
  CHECK(j["a"].array().size() == 4);
  CHECK(j["a"].array()[0].integer() == 1);
  CHECK(j["a"].array()[1].number() == -25);
  CHECK(j["a"].array()[2].boolean());
  CHECK(j["a"].array()[3].is_null());
  CHECK(j["b"]["c"].string() == "x\n\xC3\xA9\xF0\x9F\x98\x80");
  CHECK(!j.find("z"));
  CHECK_THROWS(j["z"]);
  CHECK_THROWS(j["a"].string());
  CHECK_THROWS(Json::parse("1.5").integer());
}

TEST("json: broken text is refused") {
  for (const char* bad : {"", "{", "[1,]", "{\"a\"}", "{\"a\":1,}", "01", "-", "+1", "nan", "inf", "tru", "\"a", "\"\\x\"", "\"\\ud800\"", "\"\\ud800\\u0041\"", "1 2", "\"\n\""})
    CHECK_THROWS(Json::parse(bad));
  CHECK_THROWS(Json::parse(std::string(100000, '[')));
}

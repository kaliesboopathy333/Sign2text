#include <ESP8266WiFi.h>
#include <LiquidCrystal_I2C.h>

// Wi-Fi credentials
const char* ssid = "OPPO A15s";       
const char* password = "ledsms01";

// LCD setup (0x27 or 0x3F)
LiquidCrystal_I2C lcd(0x27, 16, 2);

// HTTP server
WiFiServer server(80);

void setup() {
  Serial.begin(115200);
  lcd.init();
  lcd.backlight();

  lcd.setCursor(0, 0);
  lcd.print("Connecting WiFi");
  Serial.println("Connecting to WiFi...");

  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nConnected!");
  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());

  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("WiFi Connected!");
  lcd.setCursor(0, 1);
  lcd.print(WiFi.localIP().toString());

  server.begin();
}

void loop() {
  WiFiClient client = server.available();
  if (!client) return;

  // Read the first line of HTTP request (request line)
  String req = client.readStringUntil('\n');
  req.trim(); // remove \r or spaces

  String msg = "";
  if (req.startsWith("GET /display?word=")) {
    int start = req.indexOf('=') + 1;
    int end = req.indexOf(' ', start); // space before HTTP/1.1
    if (end == -1) end = req.length();
    msg = req.substring(start, end);
    msg.replace("%20", " "); // decode spaces
  }

  // Update LCD only if message exists
  if (msg.length() > 0) {
    lcd.clear();
    int firstLineLen = msg.length() > 16 ? 16 : msg.length();
    lcd.setCursor(0, 0);
    lcd.print(msg.substring(0, firstLineLen));

    if (msg.length() > 16) {
      int secondLineLen = msg.length() > 32 ? 32 : msg.length();
      lcd.setCursor(0, 1);
      lcd.print(msg.substring(16, secondLineLen));
    }

    Serial.print("Displaying: ");
    Serial.println(msg);
  }

  // Send HTTP response
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: text/plain");
  client.println("Connection: close");
  client.println();
  client.println("Displayed: " + msg);

  client.stop();
  delay(50);
}